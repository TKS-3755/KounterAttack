"""
Kounter Me
By: Tonmoy KS

Patched version. Changes vs. the original are marked with  # FIX:
"""

# ================================================================================
#                               CONFIGURATION
# ================================================================================
CONFIG = {
    # --- Memory allocation ---
    "GUESSER_BUFFER_BYTES": 32 * 1024 * 1024,  # 32 MB
    "PICKER_BUFFER_BYTES":  64 * 1024 * 1024,  # 64 MB

    # --- Training curriculum: games per magnitude (10^2 to 10^7) ---
    "PHASES": [
        (2_667, 100),           # 10^2 (Limit:  7 turns)
        (2_667, 1_000),         # 10^3 (Limit: 10 turns)
        (2_667, 10_000),        # 10^4 (Limit: 14 turns)
        (2_667, 100_000),       # 10^5 (Limit: 17 turns)
        (2_667, 1_000_000),     # 10^6 (Limit: 20 turns)
        (2_665, 10_000_000),    # 10^7 (Limit: 24 turns)
    ],

    # --- RL hyperparameters ---
    "GAMMA": 0.99,
    "LR": 3e-4,
    "BATCH_SIZE": 256,
    "TRAIN_EVERY": 8,             # guesser: one DQN update every N env steps; picker: replay step every N games
    "TARGET_UPDATE_EVERY": 50,    # hard target-net sync every N DQN updates
    "PICKER_BINS": 256,
    "PICKER_ENTROPY_COEF": 0.02,
    "GRAD_CLIP": 5.0,
    "EPS_START": 0.6,
    "EPS_END": 0.05,
    "EPS_DECAY_FRAC": 0.5,        # fraction of total games over which epsilon decays
    "PER_ALPHA": 0.6,
    "PER_BETA_START": 0.4,
    "PER_BETA_STEPS": 20_000,

    # --- Opponent modeling ---
    "HISTORY_SEQUENCE_LEN": 10,
    "SNIPE_THRESHOLD": 0.50,
    "UNIFORM_MIX": 0.05,          # FIX: uniform floor on the density so rare targets stay reachable
    "PICKER_JITTER": True,        # FIX: picker targets are spread inside a bin, not stuck on 256 grid points
    "HUMAN_SIM_FRACTION": 0.2,    # FIX: share of training blocks played against a simulated biased human
    "OPPONENT_BLOCK_GAMES": 40,   # games per opponent "persona" block

    # --- Rewards ---
    "GUESSER_WIN_BONUS": 50.0,
    "GUESSER_STEP_PENALTY": 0.05,
    "GUESSER_FAIL_PENALTY": 50.0,
    "DISTANCE_SHAPING": 10.0,
    "REWARD_SCALE": 0.01,         # FIX: guesser rewards scaled before entering the replay buffer
    "PICKER_MOVE_REWARD_SCALE": 1.0,
    "PICKER_TIMEOUT_BONUS": 50.0,   # FIX: was hard-coded
    "PICKER_LOSS_PENALTY": 50.0,    # FIX: was hard-coded -50.0
    "PICKER_REWARD_NORM": 50.0,     # FIX: picker rewards normalised before use

    # --- Logging / checkpointing ---
    "LOG_EVERY": 100,
    "CHECKPOINT_DIR": "GNG_weights",
    "CHECKPOINT_EVERY_GAMES": 500,
    "FINAL_WEIGHTS_NAME": "KMAI_model_final.pt",
    "SEED": 73,
}

# ==============================================================================
# IMPORTS & GLOBAL SETUP
# ==============================================================================
import os
import re
import glob
import copy
import math
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

random.seed(CONFIG["SEED"])
np.random.seed(CONFIG["SEED"])
torch.manual_seed(CONFIG["SEED"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TACTICAL_DIM = 8
LATENT_DIM = 64
GUESSER_STATE_DIM = TACTICAL_DIM + LATENT_DIM

# FIX: the 6 guesser actions now exist for real (the dueling head was never used before).
# 0 = snipe the peak; 1..5 = cut the window at this quantile of probability mass.
NUM_ACTIONS = 6
QUANTILES = [None, 0.5, 0.4, 0.6, 0.3, 0.7]


# ==============================================================================
# 1. SUMTREE & HARD MEMORY BUFFER (PER)
# ==============================================================================
class SumTree:
    """Array-backed sum tree. FIX: leaves padded to a power of two, parents recomputed
    from children (no float drift), and traversal never walks into an empty leaf."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.leaves = 1 << max(0, (capacity - 1).bit_length())
        self.tree = np.zeros(2 * self.leaves, dtype=np.float64)
        self.data_pointer = 0
        self.size = 0

    def add(self, priority: float):
        self.update(self.data_pointer + self.leaves, priority)
        self.data_pointer = (self.data_pointer + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def update(self, tree_idx: int, priority: float):
        self.tree[tree_idx] = priority
        tree_idx //= 2
        while tree_idx >= 1:
            self.tree[tree_idx] = self.tree[2 * tree_idx] + self.tree[2 * tree_idx + 1]
            tree_idx //= 2

    def get_leaf(self, v: float):
        idx = 1
        while idx < self.leaves:
            left = 2 * idx
            if v <= self.tree[left] or self.tree[left + 1] <= 0.0:
                idx = left
            else:
                v -= self.tree[left]
                idx = left + 1
        return idx, self.tree[idx], idx - self.leaves

    @property
    def total_priority(self):
        return self.tree[1]


class HardPrioritizedBuffer:
    def __init__(self, byte_budget: int, state_dim: int, alpha: float = 0.6,
                 beta: float = 0.4, beta_steps: int = 20_000, store_next: bool = True):
        self.alpha = alpha
        self.beta = beta
        self.beta_inc = (1.0 - beta) / max(1, beta_steps)
        self.max_priority = 1.0          # FIX: kept in already-powered space (was powered twice)
        self.store_next = store_next

        bytes_per_row = state_dim * 4 * (2 if store_next else 1) + 8 + 4 + 1 + 8
        self.capacity = max(2000, byte_budget // bytes_per_row)
        self.tree = SumTree(self.capacity)
        self.states = np.zeros((self.capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.next_states = np.zeros((self.capacity, state_dim), dtype=np.float32) if store_next else None
        self.dones = np.zeros(self.capacity, dtype=np.bool_)
        self.aux = np.zeros(self.capacity, dtype=np.int64)   # guesser: next-state legal-action mask; picker: first-guess bin

    def push(self, state, action, reward, next_state=None, done=False, aux=0):
        idx = self.tree.data_pointer
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        if self.store_next and next_state is not None:
            self.next_states[idx] = next_state
        self.dones[idx] = done
        self.aux[idx] = aux
        self.tree.add(self.max_priority)

    def sample(self, batch_size: int):
        indices, tree_indices, priorities = [], [], []
        total = self.tree.total_priority
        segment = total / batch_size
        self.beta = min(1.0, self.beta + self.beta_inc)

        for i in range(batch_size):
            v = random.uniform(segment * i, segment * (i + 1))
            t_idx, p, d_idx = self.tree.get_leaf(v)
            if p <= 0.0 or d_idx >= self.tree.size:      # float edge case: fall back to a random valid slot
                d_idx = random.randrange(self.tree.size)
                t_idx = d_idx + self.tree.leaves
                p = self.tree.tree[t_idx]
            indices.append(d_idx)
            tree_indices.append(t_idx)
            priorities.append(p)

        probs = np.array(priorities) / (total + 1e-12)
        is_weights = np.power(self.tree.size * probs + 1e-12, -self.beta)
        is_weights /= (is_weights.max() + 1e-12)

        def T(x):
            return torch.from_numpy(x).to(device)

        batch = (
            T(self.states[indices]),
            T(self.actions[indices]),
            T(self.rewards[indices]),
            T(self.next_states[indices]) if self.store_next else None,
            T(self.dones[indices]),
            T(self.aux[indices]),
        )
        return batch, tree_indices, torch.tensor(is_weights, dtype=torch.float32, device=device)

    def update_priorities(self, tree_indices, td_errors):
        for t_idx, td in zip(tree_indices, td_errors):
            p = (abs(float(td)) + 1e-5) ** self.alpha
            self.max_priority = max(self.max_priority, p)
            self.tree.update(t_idx, p)

    def __len__(self):
        return self.tree.size


# ==============================================================================
# 2. NEURAL NETWORKS (OPPONENT MODELING & TACTICS)
# ==============================================================================
class OpponentGRU(nn.Module):
    def __init__(self, step_features=4, hidden_dim=LATENT_DIM):
        super().__init__()
        self.gru = nn.GRU(step_features, hidden_dim, batch_first=True)

    def forward(self, history):
        _, h_n = self.gru(history)
        return h_n[-1]                     # (batch, hidden)


class PsychologicalPickerNet(nn.Module):
    def __init__(self, history_len=10, num_bins=256, hidden_dim=LATENT_DIM):
        super().__init__()
        self.encoder = OpponentGRU(step_features=4, hidden_dim=hidden_dim)
        self.guesser_first_move_predictor = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.ReLU(), nn.Linear(128, num_bins)
        )
        self.target_actor = nn.Sequential(
            nn.Linear(hidden_dim + num_bins, 128), nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, num_bins)
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, 1)
        )

    def forward(self, guesser_history):
        z = self.encoder(guesser_history)
        pred_move = self.guesser_first_move_predictor(z)
        combined = torch.cat([z, torch.softmax(pred_move, dim=-1)], dim=-1)
        return Categorical(logits=self.target_actor(combined)), self.critic(z), pred_move


class PsychologicalGuesserNet(nn.Module):
    def __init__(self, history_len=10, num_bins=256, in_features=TACTICAL_DIM, hidden_dim=LATENT_DIM):
        super().__init__()
        self.encoder = OpponentGRU(step_features=4, hidden_dim=hidden_dim)
        self.density_head = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, num_bins)
        )
        self.tactical_shared = nn.Sequential(
            nn.Linear(in_features + hidden_dim, 128), nn.LayerNorm(128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU()
        )
        self.val_stream = nn.Linear(128, 1)
        self.adv_stream = nn.Linear(128, NUM_ACTIONS)

    def estimate_density(self, picker_history):
        z = self.encoder(picker_history)
        return torch.softmax(self.density_head(z), dim=-1), z

    def q_values(self, state):
        """FIX: dueling Q-head is now actually used. state = [tactical(8) | z(64)]."""
        h = self.tactical_shared(state)
        v = self.val_stream(h)
        a = self.adv_stream(h)
        return v + a - a.mean(dim=-1, keepdim=True)


# ==============================================================================
# 3. ENVIRONMENT + SIMULATED HUMAN OPPONENT
# ==============================================================================
def tactical_features(low, high, turn, last_dir, max_range, max_turns):
    """FIX: only information a real guesser can observe. The original fed the TRUE distance to
    the target (prev_distance) into the state, which does not exist in a real game."""
    span = max(1, high - low + 1)
    log_span = math.log2(span)
    slack = ((max_turns - turn) - log_span) / max_turns
    return np.array([
        low / max_range,
        high / max_range,
        span / (max_range + 1.0),
        turn / max_turns,
        (max_turns - turn) / max_turns,
        float(last_dir),                                   # +1 last feedback "higher", -1 "lower", 0 none
        log_span / math.log2(max_range + 1.0),
        max(-1.0, min(1.0, slack)),                        # turns to spare vs. bisection need
    ], dtype=np.float32)


class HumanSimulator:
    """FIX: the original never modelled human biases at all. This generates targets with the
    biases the README describes: anti-round numbers, favourite last digits (3/7), edge
    avoidance, avoiding the exact centre, and gambler's-fallacy alternation. Each 'persona'
    has fixed traits so the GRU can infer them from history."""

    def __init__(self):
        self.new_persona()

    def new_persona(self):
        self.fav_digit = random.choice([3, 7])
        self.fav_strength = random.uniform(0.3, 0.8)
        self.alt_strength = random.uniform(0.3, 0.85)
        self.edge_margin = random.uniform(0.08, 0.20)
        self.last_upper = None

    def sample(self, M: int) -> int:
        if self.last_upper is not None and random.random() < self.alt_strength:
            want_upper = not self.last_upper
        else:
            want_upper = random.random() < 0.5
        if want_upper:
            u = random.uniform(0.55, 1.0 - self.edge_margin)
        else:
            u = random.uniform(self.edge_margin, 0.45)
        x = int(round(u * M))
        if M >= 100:
            if random.random() < self.fav_strength:
                x = (x // 10) * 10 + self.fav_digit
            if x % 10 == 0 or x == M // 2:
                x += random.choice([-3, -1, 1, 3])
        x = min(max(x, 0), M)
        self.last_upper = x > M / 2
        return x


class PsychologicalGameEnv:
    def __init__(self, config):
        self.config = config
        self.phases = config["PHASES"]
        self.current_phase_idx = 0
        self.max_range = self.phases[0][1]
        self.max_turns = math.ceil(math.log2(self.max_range))
        self.history_len = config["HISTORY_SEQUENCE_LEN"]

        self.picker_target_history = []
        self.guesser_open_history = []
        self.target = None
        self.low = 0
        self.high = 0
        self.turn = 0
        self.prev_distance = 0
        self.first_guess = None
        self.last_dir = 0
        self.done = False

    def check_phase_transition(self, game_idx):
        """Returns True if the curriculum phase changed on this game."""
        accumulated = 0
        for idx, (p_games, p_range) in enumerate(self.phases):
            accumulated += p_games
            if game_idx <= accumulated:
                if self.current_phase_idx != idx:
                    self.current_phase_idx = idx
                    self.max_range = p_range
                    self.max_turns = math.ceil(math.log2(self.max_range))
                    print(f"\n>>> [Curriculum Shift] Phase {idx+1}/{len(self.phases)} | "
                          f"Range: [0, {self.max_range:,}] | Max Turns: {self.max_turns}")
                    return True
                break
        return False

    def get_history_tensor(self, history_list):
        seq = list(history_list[-self.history_len:])
        while len(seq) < self.history_len:
            seq.insert(0, [0.0, 0.0, 0.0, 0.0])
        return torch.tensor([seq], dtype=torch.float32, device=device)

    def start_game(self, target_int: int):
        self.target = int(target_int)
        self.low = 0
        self.high = self.max_range
        self.turn = 0
        self.first_guess = None
        self.last_dir = 0
        self.prev_distance = max(self.target, self.max_range - self.target)
        self.done = False
        return self.get_tactical_state()

    def get_tactical_state(self):
        return tactical_features(self.low, self.high, self.turn, self.last_dir,
                                 self.max_range, self.max_turns)

    def step(self, guess: int):
        cfg = self.config
        self.turn += 1
        guess = int(min(max(guess, self.low), self.high))
        if self.first_guess is None:
            self.first_guess = guess

        curr_distance = abs(guess - self.target)
        # The true distance is used ONLY inside the reward (training signal), never in the state.
        shaping = (self.prev_distance - curr_distance) / self.max_range * cfg["DISTANCE_SHAPING"]
        step_reward = shaping - cfg["GUESSER_STEP_PENALTY"]
        self.prev_distance = curr_distance

        won = (guess == self.target)
        timeout = (self.turn >= self.max_turns)

        if won:
            step_reward += cfg["GUESSER_WIN_BONUS"]
            self.done = True
        elif timeout:
            step_reward -= cfg["GUESSER_FAIL_PENALTY"]
            self.done = True
        else:
            if guess < self.target:
                self.low = guess + 1
                self.last_dir = 1
            else:
                self.high = guess - 1
                self.last_dir = -1
            if self.low > self.high:
                step_reward -= cfg["GUESSER_FAIL_PENALTY"]
                self.done = True

        picker_reward = 0.0
        if self.done:
            picker_reward = self.turn * cfg["PICKER_MOVE_REWARD_SCALE"] + (
                cfg["PICKER_TIMEOUT_BONUS"] if not won else -cfg["PICKER_LOSS_PENALTY"]
            )
        return self.get_tactical_state(), step_reward, picker_reward, self.done, {
            "won": won, "turns": self.turn, "target": self.target, "guess": guess
        }

    def _features(self, x: int):
        half = self.max_range // 2
        return [
            x / self.max_range,
            1.0 if x > half else 0.0,
            1.0 if x % 2 != 0 else 0.0,
            abs(x - half) / (half + 1e-5),
        ]

    def register_game(self, target: int, first_guess: int):
        self.picker_target_history.append(self._features(target))
        self.guesser_open_history.append(self._features(first_guess))


# ==============================================================================
# 4. GAME SYSTEM MANAGER (TRAIN ENGINE & PLAY ENGINE)
# ==============================================================================
def _torch_load(path):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:                       # older torch without weights_only
        return torch.load(path, map_location=device)


class GameSystem:
    def __init__(self, config):
        self.config = config
        self.env = PsychologicalGameEnv(config)
        self.human_sim = HumanSimulator()
        self.bins = config["PICKER_BINS"]
        self.hist_len = config["HISTORY_SEQUENCE_LEN"]
        self._edge_cache, self._grid_cache = {}, {}

        self.guesser_buffer = HardPrioritizedBuffer(
            config["GUESSER_BUFFER_BYTES"], GUESSER_STATE_DIM, config["PER_ALPHA"],
            config["PER_BETA_START"], config["PER_BETA_STEPS"], store_next=True)
        self.picker_buffer = HardPrioritizedBuffer(
            config["PICKER_BUFFER_BYTES"], self.hist_len * 4, config["PER_ALPHA"],
            config["PER_BETA_START"], config["PER_BETA_STEPS"], store_next=False)

        self.picker = PsychologicalPickerNet(self.hist_len, self.bins).to(device)
        self.guesser = PsychologicalGuesserNet(self.hist_len, self.bins).to(device)
        self.guesser_target = copy.deepcopy(self.guesser).to(device)
        self.guesser_target.eval()

        g = self.guesser
        density_params = list(g.encoder.parameters()) + list(g.density_head.parameters())
        tactical_params = (list(g.tactical_shared.parameters()) + list(g.val_stream.parameters())
                           + list(g.adv_stream.parameters()))
        self.density_opt = optim.Adam(density_params, lr=config["LR"])
        self.tactical_opt = optim.Adam(tactical_params, lr=config["LR"])
        self.picker_opt = optim.Adam(self.picker.parameters(), lr=config["LR"])

        self.global_steps = 0
        self.dqn_updates = 0
        self.opponent = "picker"
        self.block_left = 0

    # ------------------------------------------------------------------ bins <-> integers
    def _edges(self, M):
        if M not in self._edge_cache:
            e = (np.arange(self.bins + 1) - 0.5) / (self.bins - 1) * M
            e[0] = 0.0
            e[-1] = M + 1.0
            self._edge_cache[M] = e
        return self._edge_cache[M]

    def _grid(self, M):
        if M not in self._grid_cache:
            self._grid_cache[M] = np.rint(np.arange(self.bins) / (self.bins - 1) * M).astype(np.int64)
        return self._grid_cache[M]

    def int_to_bin(self, x, M):
        return int(min(self.bins - 1, max(0, round(x / M * (self.bins - 1)))))

    def bin_to_target(self, b, M):
        """FIX: optionally jitter inside the bin so targets are not limited to 256 grid values."""
        grid_val = int(self._grid(M)[b])
        if not self.config["PICKER_JITTER"]:
            return grid_val
        e = self._edges(M)
        lo = int(math.ceil(e[b]))
        hi = min(M, int(math.ceil(e[b + 1])) - 1)
        return random.randint(lo, hi) if hi >= lo else grid_val

    # ------------------------------------------------------------------ guess engine
    def analyze(self, density, low, high):
        """FIX: replaces execute_psychological_guess. Probability mass is computed over the
        INTEGER window [low, high] using each bin's true overlap with it (probability spread
        evenly inside a bin), so it keeps working after the window shrinks below one bin.
        The original rounded bin edges the wrong way and degenerated to a linear scan."""
        M = self.env.max_range
        mix = self.config["UNIFORM_MIX"]
        e = self._edges(M)
        lo_e, hi_e = e[:-1], e[1:]
        ov = np.clip(np.minimum(high + 1.0, hi_e) - np.maximum(float(low), lo_e), 0.0, None)
        width = np.maximum(hi_e - lo_e, 1e-9)
        m = (1.0 - mix) * density * (ov / width) + mix * ov / (M + 1.0)
        S = float(m.sum())

        gp = self._grid(M)
        valid = (gp >= low) & (gp <= high)
        snipe_guess, conf = None, 0.0
        if valid.any() and S > 1e-12:
            ug, inv = np.unique(gp[valid], return_inverse=True)
            agg = np.bincount(inv, weights=(1.0 - mix) * density[valid])
            k = int(agg.argmax())
            snipe_guess, conf = int(ug[k]), float(agg[k] / S)

        mask = 0b111110
        if snipe_guess is not None and conf > self.config["SNIPE_THRESHOLD"]:
            mask |= 1
        return {"m": m, "S": S, "cum": np.cumsum(m), "lo_e": lo_e, "ov": ov,
                "snipe_guess": snipe_guess, "conf": conf, "mask": mask,
                "low": low, "high": high}

    def guess_from_action(self, action, an):
        low, high = an["low"], an["high"]
        if action == 0 and an["snipe_guess"] is not None:
            return min(max(an["snipe_guess"], low), high), "SNIPE"
        q = QUANTILES[action] if action != 0 else 0.5
        S = an["S"]
        if S <= 1e-12:
            return (low + high) // 2, "MIDPOINT"
        target_mass = q * S
        k = min(int(np.searchsorted(an["cum"], target_mass)), self.bins - 1)
        prev = float(an["cum"][k - 1]) if k > 0 else 0.0
        mk = float(an["m"][k])
        frac = (target_mass - prev) / mk if mk > 0 else 0.5
        x = max(float(low), an["lo_e"][k]) + min(max(frac, 0.0), 1.0) * an["ov"][k]
        return min(max(int(math.floor(x)), low), high), f"CDF_{int(q * 100)}"

    # ------------------------------------------------------------------ action selection
    def greedy_action(self, s_vec, mask):
        with torch.no_grad():
            s = torch.tensor(s_vec, dtype=torch.float32, device=device).unsqueeze(0)
            q = self.guesser.q_values(s).squeeze(0)
        legal = torch.tensor([(mask >> i) & 1 for i in range(NUM_ACTIONS)], dtype=torch.bool, device=device)
        return int(q.masked_fill(~legal, -1e9).argmax().item())

    def select_action(self, s_vec, mask, eps):
        if random.random() < eps:
            return random.choice([i for i in range(NUM_ACTIONS) if (mask >> i) & 1])
        if slack < 0:
            mask = 0b000010
        return self.greedy_action(s_vec, mask)

    # ------------------------------------------------------------------ learning updates
    def _dqn_update(self):
        cfg = self.config
        (s, a, r, ns, d, aux), tidx, w = self.guesser_buffer.sample(cfg["BATCH_SIZE"])
        q = self.guesser.q_values(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            shifts = torch.arange(NUM_ACTIONS, device=device)
            legal = ((aux.unsqueeze(1) >> shifts) & 1).bool()
            next_a = self.guesser.q_values(ns).masked_fill(~legal, -1e9).argmax(1, keepdim=True)   # double DQN
            q_next = self.guesser_target.q_values(ns).gather(1, next_a).squeeze(1)
            target = r + cfg["GAMMA"] * q_next * (~d).float()
        td = target - q
        loss = (w * F.smooth_l1_loss(q, target, reduction="none")).mean()
        self.tactical_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.guesser.parameters(), cfg["GRAD_CLIP"])
        self.tactical_opt.step()
        self.guesser_buffer.update_priorities(tidx, td.detach().abs().cpu().numpy())
        self.dqn_updates += 1
        if self.dqn_updates % cfg["TARGET_UPDATE_EVERY"] == 0:
            self.guesser_target.load_state_dict(self.guesser.state_dict())

    def _picker_replay_update(self):
        cfg = self.config
        (s, a, r, _, d, aux), tidx, w = self.picker_buffer.sample(cfg["BATCH_SIZE"])
        hist = s.view(-1, self.hist_len, 4)
        z = self.picker.encoder(hist)
        v = self.picker.critic(z).squeeze(-1)
        pred = self.picker.guesser_first_move_predictor(z)
        td = r - v
        loss = 0.5 * (w * td.pow(2)).mean() + F.cross_entropy(pred, aux)
        self.picker_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.picker.parameters(), cfg["GRAD_CLIP"])
        self.picker_opt.step()
        self.picker_buffer.update_priorities(tidx, td.detach().abs().cpu().numpy())

    def _start_block(self):
        self.env.picker_target_history.clear()
        self.env.guesser_open_history.clear()
        self.opponent = "human_sim" if random.random() < self.config["HUMAN_SIM_FRACTION"] else "picker"
        if self.opponent == "human_sim":
            self.human_sim.new_persona()
        self.block_left = self.config["OPPONENT_BLOCK_GAMES"]

    # ==========================================================================
    # STATE 1: TRAINING MODE
    # ==========================================================================
    def run_training_mode(self):
        cfg = self.config
        # --- RESUME TRAINING PATCH ---
        import os
        checkpoint_paths = [
            "GNG_weights/psychological_model_final.pt",
            "GNG_weights/checkpoint_latest.pt"
        ]
        loaded_weights = False
        for path in checkpoint_paths:
            if os.path.exists(path):
                print(f"\n >>> [Resume Training] Found existing weights at {path}. Loading weights...")
                try:
                    ckpt = _torch_load(path)
                    self.picker.load_state_dict(ckpt["picker"])
                    self.guesser.load_state_dict(ckpt["guesser"])
                    self.guesser_target.load_state_dict(ckpt["guesser"])
                    print(" >>> [Resume Training] Success! Continuing training on top of loaded weights.\n")
                    loaded_weights = True
                    break
                except Exception as e:
                    print(f" >>> [Resume Training] Error loading {path}: {e}. Trying next or starting fresh.")
        if not loaded_weights:
            print("\n >>> [Resume Training] No weights found or failed to load. Starting training from scratch.\n")
        # -----------------------------

        total_games = sum(p[0] for p in cfg["PHASES"])
        print("\n" + "=" * 75)
        print(f"      [STATE 1: TRAINING MODE] {total_games:,} GAMES ACROSS {len(cfg['PHASES'])} MAGNITUDES")
        print(f"      Checkpoints save every {cfg['CHECKPOINT_EVERY_GAMES']} games. "
              f"Buffers: guesser {self.guesser_buffer.capacity:,} / picker {self.picker_buffer.capacity:,} rows")
        print("=" * 75)

        self.picker.train()
        self.guesser.train()
        stats = []   # (opponent, won, turns, first_strategy)
        B = self.bins

        for game_idx in range(1, total_games + 1):
            phase_changed = self.env.check_phase_transition(game_idx)
            if phase_changed or self.block_left <= 0:
                self._start_block()
            self.block_left -= 1

            M = self.env.max_range
            eps = max(cfg["EPS_END"], cfg["EPS_START"] - (cfg["EPS_START"] - cfg["EPS_END"])
                      * game_idx / max(1.0, cfg["EPS_DECAY_FRAC"] * total_games))

            # 1. Opponent chooses the secret number
            target_dist = p_val = pred_move = None
            if self.opponent == "picker":
                g_hist = self.env.get_history_tensor(self.env.guesser_open_history)
                target_dist, p_val, pred_move = self.picker(g_hist)
                picker_action_bin = int(target_dist.sample().item())
                target_int = self.bin_to_target(picker_action_bin, M)
            else:
                target_int = self.human_sim.sample(M)
            target_bin = self.int_to_bin(target_int, M)

            # 2. Guesser forms its belief from the opponent's history
            p_hist = self.env.get_history_tensor(self.env.picker_target_history)
            with torch.no_grad():
                density_t, z_t = self.guesser.estimate_density(p_hist)
            density = density_t.squeeze(0).cpu().numpy().astype(np.float64)
            z_np = z_t.squeeze(0).cpu().numpy()

            # 3. Play the game (DQN picks snipe / quantile-cut each turn)
            state = self.env.start_game(target_int)
            s_vec = np.concatenate([state, z_np])
            analysis = self.analyze(density, self.env.low, self.env.high)
            done, first_strat, info, p_rew = False, "", {}, 0.0
            while not done:
                action = self.select_action(s_vec, analysis["mask"], eps)
                guess_int, strat = self.guess_from_action(action, analysis)
                if not first_strat:
                    first_strat = strat
                next_state, g_rew, p_rew, done, info = self.env.step(guess_int)
                ns_vec = np.concatenate([next_state, z_np])
                if done:
                    next_analysis, next_mask = None, 0b111111
                else:
                    next_analysis = self.analyze(density, self.env.low, self.env.high)
                    next_mask = next_analysis["mask"]
                self.guesser_buffer.push(s_vec, action, g_rew * cfg["REWARD_SCALE"], ns_vec, done, next_mask)
                s_vec, analysis = ns_vec, next_analysis
                self.global_steps += 1
                if (self.global_steps % cfg["TRAIN_EVERY"] == 0
                        and len(self.guesser_buffer) >= cfg["BATCH_SIZE"]):
                    self._dqn_update()

            # 4. Supervised belief alignment for the guesser's density head
            density_pred, _ = self.guesser.estimate_density(p_hist)
            belief_loss = F.cross_entropy(density_pred, torch.tensor([target_bin], dtype=torch.long, device=device))
            self.density_opt.zero_grad()
            belief_loss.backward()
            nn.utils.clip_grad_norm_(self.guesser.parameters(), cfg["GRAD_CLIP"])
            self.density_opt.step()

            # 5. Picker update (only when the picker itself produced the target)
            if self.opponent == "picker":
                r = p_rew / cfg["PICKER_REWARD_NORM"]
                first_bin = self.int_to_bin(self.env.first_guess, M)
                mind_read_loss = F.cross_entropy(pred_move, torch.tensor([first_bin], dtype=torch.long, device=device))
                value = p_val.squeeze()
                logp = target_dist.log_prob(torch.tensor([picker_action_bin], device=device)).squeeze()
                advantage = (r - value).detach()
                p_loss = (-(logp * advantage)
                          - cfg["PICKER_ENTROPY_COEF"] * target_dist.entropy().mean()
                          + 0.5 * (value - r).pow(2)
                          + mind_read_loss)
                self.picker_opt.zero_grad()
                p_loss.backward()
                nn.utils.clip_grad_norm_(self.picker.parameters(), cfg["GRAD_CLIP"])
                self.picker_opt.step()

                self.picker_buffer.push(g_hist.squeeze(0).reshape(-1).cpu().numpy(), picker_action_bin,
                                        r, None, True, first_bin)
                if game_idx % cfg["TRAIN_EVERY"] == 0 and len(self.picker_buffer) >= cfg["BATCH_SIZE"]:
                    self._picker_replay_update()

            self.env.register_game(target_int, self.env.first_guess)
            stats.append((self.opponent, 1 if info["won"] else 0, info["turns"], first_strat))

            if game_idx % cfg["LOG_EVERY"] == 0 or game_idx == total_games:
                self._log(game_idx, total_games, stats[-cfg["LOG_EVERY"]:], eps)
            if game_idx % cfg["CHECKPOINT_EVERY_GAMES"] == 0:
                self.save_checkpoint(game_idx)

        self.save_checkpoint(total_games, final=True)
        print(f"\n[✓] Training complete across all {len(cfg['PHASES'])} magnitude phases!")

    def _log(self, game_idx, total, window, eps):
        n = max(1, len(window))
        win = 100.0 * sum(s[1] for s in window) / n
        avg = sum(s[2] for s in window) / n
        snipe = 100.0 * sum(1 for s in window if s[3] == "SNIPE") / n
        parts = []
        for name in ("picker", "human_sim"):
            sub = [s for s in window if s[0] == name]
            if sub:
                parts.append(f"{name}: {sum(s[2] for s in sub) / len(sub):.2f}t")
        print(f"Game {game_idx:5d}/{total} | Range: [0, {self.env.max_range:10,d}] | Win: {win:5.1f}% | "
              f"Avg Turns: {avg:4.2f}/{self.env.max_turns} | Snipes: {snipe:4.1f}% | eps {eps:.2f} | "
              + " ".join(parts))

    def _payload(self, game_idx):
        return {
            "game_idx": game_idx,
            "picker": self.picker.state_dict(),
            "guesser": self.guesser.state_dict(),
            "picker_opt": self.picker_opt.state_dict(),
            "density_opt": self.density_opt.state_dict(),
            "tactical_opt": self.tactical_opt.state_dict(),
            "config": self.config,
        }

    def save_checkpoint(self, game_idx: int, final: bool = False):
        d = self.config["CHECKPOINT_DIR"]
        os.makedirs(d, exist_ok=True)           # FIX: no directory creation at import time
        payload = self._payload(game_idx)
        if final:
            path = os.path.join(d, self.config["FINAL_WEIGHTS_NAME"])
            torch.save(payload, path)
            torch.save(payload, os.path.join(d, "checkpoint_latest.pt"))
            print(f" >>> [Final weights saved] -> {path}")
            try:                                 # FIX: README promised Colab download; it was missing
                from google.colab import files  # type: ignore
                files.download(path)
            except Exception:
                pass
            return
        ckpt_path = os.path.join(d, f"checkpoint_{game_idx}.pt")
        torch.save(payload, ckpt_path)
        torch.save(payload, os.path.join(d, "checkpoint_latest.pt"))
        print(f" >>> [Checkpoint Saved] -> {ckpt_path} (Synced to checkpoint_latest.pt)")

    # ==========================================================================
    # STATE 2: PLAYING MODE (STRICT INFERENCE, WEIGHTS FROZEN)
    # ==========================================================================
    def _find_checkpoint(self):
        d = self.config["CHECKPOINT_DIR"]
        latest = os.path.join(d, "checkpoint_latest.pt")
        if os.path.exists(latest):
            return latest
        final = os.path.join(d, self.config["FINAL_WEIGHTS_NAME"])
        if os.path.exists(final):
            return final
        cands = []
        for p in glob.glob(os.path.join(d, "checkpoint_*.pt")):
            m = re.search(r"checkpoint_(\d+)\.pt$", p)
            if m:
                cands.append((int(m.group(1)), p))
        return max(cands)[1] if cands else None

    def load_latest_checkpoint(self):
        path = self._find_checkpoint()
        if path is None:
            print("\n[!] No checkpoint found. Please run Training Mode first (Option 1).")
            return False
        ckpt = _torch_load(path)
        self.picker.load_state_dict(ckpt["picker"])
        self.guesser.load_state_dict(ckpt["guesser"])
        self.guesser_target.load_state_dict(ckpt["guesser"])
        gi = ckpt.get("game_idx")
        print(f"\n[✓] Successfully loaded checkpoint: {path}")
        print(f"[✓] Checkpoint trained up to game: {gi:,}" if isinstance(gi, int)
              else "[✓] Checkpoint trained up to game: (unknown)")   # FIX: f"{'Final':,}" used to crash
        return True

    @staticmethod
    def _read_int(prompt, lo, hi):
        while True:                              # FIX: invalid input no longer silently becomes a guess
            raw = input(prompt).replace(",", "").strip()
            try:
                val = int(raw)
            except ValueError:
                print("  Please enter a whole number.")
                continue
            if lo <= val <= hi:
                return val
            print(f"  Please enter a number between {lo:,} and {hi:,}.")

    def run_playing_mode(self):
        if not self.load_latest_checkpoint():
            return
        self.picker.eval()
        self.guesser.eval()

        print("\n" + "=" * 70)
        print("          [STATE 2: PLAYING MODE] (WEIGHTS FROZEN)")
        print("=" * 70)
        print("Choose Sub-Mode:")
        print("1. You pick a secret number -> AI Guesser reads your mind.")
        print("2. AI Picker picks a secret number -> You try to guess it.")
        choice = input("\nSelect (1 or 2): ").strip()
        if choice not in ("1", "2"):
            print("[!] Invalid selection.")
            return

        print("\nSelect Magnitude Range:")
        print("1. 10^2  (0 to 100)          -> Turn Limit: 7")
        print("2. 10^3  (0 to 1,000)        -> Turn Limit: 10")
        print("3. 10^4  (0 to 10,000)       -> Turn Limit: 14")
        print("4. 10^5  (0 to 100,000)      -> Turn Limit: 17")
        print("5. 10^6  (0 to 1,000,000)    -> Turn Limit: 20")
        print("6. 10^7  (0 to 10,000,000)   -> Turn Limit: 24")
        mag_choice = input("Select Magnitude (1-6) [Default 1]: ").strip()
        mag_map = {"1": 100, "2": 1_000, "3": 10_000, "4": 100_000, "5": 1_000_000, "6": 10_000_000}
        self.env.max_range = mag_map.get(mag_choice, 100)
        self.env.max_turns = math.ceil(math.log2(self.env.max_range))

        # FIX: play several rounds so the opponent history the models rely on actually builds up
        with torch.no_grad():
            while True:
                if choice == "1":
                    self._human_picks_ai_guesses()
                else:
                    self._ai_picks_human_guesses()
                again = input("\nPlay another round? (y/n): ").strip().lower()
                if again != "y":
                    break

    def _human_picks_ai_guesses(self):
        M, T = self.env.max_range, self.env.max_turns
        print(f"\n[You are the Picker] Think of a number between 0 and {M:,}.")
        print(f"Max turns allowed for AI: {T}")
        input("Press Enter when you have chosen your number...")

        p_hist = self.env.get_history_tensor(self.env.picker_target_history)
        density_t, z_t = self.guesser.estimate_density(p_hist)
        density = density_t.squeeze(0).cpu().numpy().astype(np.float64)
        z_np = z_t.squeeze(0).cpu().numpy()

        low, high, last_dir, first_guess = 0, M, 0, None
        for turn in range(1, T + 1):
            an = self.analyze(density, low, high)
            s_vec = np.concatenate([tactical_features(low, high, turn - 1, last_dir, M, T), z_np])
            action = self.greedy_action(s_vec, an["mask"])
            guess, strat = self.guess_from_action(action, an)
            if first_guess is None:
                first_guess = guess

            print(f"\nTurn {turn}/{T} -> AI Guesses: {guess:,} (Strategy: {strat})")
            while True:
                fb = input("Feedback: Is the AI (C)orrect, (H)igher, or (L)ower? ").strip().upper()
                if fb in ("C", "H", "L"):
                    break
                print("  Please answer C, H or L.")

            if fb == "C":
                print(f"\n[AI Won!] Cracked your number ({guess:,}) in {turn} turns using {strat}!")
                self.env.register_game(guess, first_guess)
                return
            if fb == "H":
                low, last_dir = guess + 1, 1
            else:
                high, last_dir = guess - 1, -1
            if low > high:
                print("\n[!] Your answers contradict each other (no number is left). Round void.")
                return

        print("\n[Human Won!] You successfully outplayed the AI's psychological model!")
        actual = input("What was your actual secret number? ").strip().replace(",", "")
        try:
            self.env.register_game(min(max(int(actual), 0), M), first_guess)
        except ValueError:
            pass

    def _ai_picks_human_guesses(self):
        M, T = self.env.max_range, self.env.max_turns
        g_hist = self.env.get_history_tensor(self.env.guesser_open_history)
        dist, _, _ = self.picker(g_hist)
        target = self.bin_to_target(int(dist.sample().item()), M)

        print(f"\n[AI is the Picker] Hidden a secret number in [0, {M:,}].")
        print(f"You have {T} turns to find it.")

        first_guess = None
        for turn in range(1, T + 1):
            guess = self._read_int(f"\nTurn {turn}/{T} - Your Guess: ", 0, M)
            if first_guess is None:
                first_guess = guess
            if guess == target:
                print(f"\n[Human Won!] You found the number ({target:,}) in {turn} turns!")
                self.env.register_game(target, first_guess)
                return
            print("→ HIGHER!" if guess < target else "→ LOWER!")

        print(f"\n[AI Won!] Time's up! The AI tricked you. The number was: {target:,}")
        self.env.register_game(target, first_guess)


# ==============================================================================
# 5. ENTRY POINT (CLI OR INTERACTIVE PROMPT)
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Psychological Number Guessing AI")
    parser.add_argument("--mode", choices=["train", "play"], help="Directly launch in 'train' or 'play' mode")
    parser.add_argument("--games-per-phase", type=int, default=None,
                        help="Override games per curriculum phase (e.g. 20 for a quick smoke test)")
    args = parser.parse_args()

    if args.games_per_phase is not None:
        CONFIG["PHASES"] = [(args.games_per_phase, r) for _, r in CONFIG["PHASES"]]

    system = GameSystem(CONFIG)

    if args.mode == "train":
        system.run_training_mode()
    elif args.mode == "play":
        system.run_playing_mode()
    else:
        print("\n" + "=" * 60)
        print("      PSYCHOLOGICAL NUMBER GAME: DUAL MODE SYSTEM")
        print("=" * 60)
        print("Select Game State:")
        print("  [1] Training Mode (AI vs AI across 10^2 to 10^7, Checkpoint every 500)")
        print("  [2] Playing Mode  (Human vs AI with Latest Frozen Checkpoint)")
        print("  [3] Exit")
        choice = input("\nEnter Choice (1/2/3): ").strip()
        if choice == "1":
            system.run_training_mode()
        elif choice == "2":
            system.run_playing_mode()
        else:
            print("Exiting...")


if __name__ == "__main__":
    main()
