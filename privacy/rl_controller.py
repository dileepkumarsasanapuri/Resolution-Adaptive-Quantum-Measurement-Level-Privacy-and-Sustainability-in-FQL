import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
from collections import Counter

RESOLUTION_MAP = {0: "low", 1: "medium", 2: "high"}
NUM_ACTIONS = 3


class RLController(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, NUM_ACTIONS)
        )

    def forward(self, state):
        return self.net(state)


class RLAgent:
    """
    True Adaptive RL Agent with:
    - UCB exploration bonus to encourage under-visited resolutions
    - Diversity penalty when any resolution < min_usage_pct
    - Cosine-annealed epsilon for sustained exploration
    - Per-episode tracking with policy preservation across episodes
    """

    def __init__(
        self,
        lr=0.01,
        epsilon_start=1.0,
        epsilon_min=0.10,
        ucb_c=1.5,
        diversity_weight=0.3,
        min_usage_pct=0.10,
        warmup_fraction=0.20,
    ):
        self.policy = RLController()
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

        # Exploration schedule
        self.epsilon_start = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon = epsilon_start

        # UCB exploration
        self.ucb_c = ucb_c
        self.action_counts = Counter({0: 0, 1: 0, 2: 0})
        self.total_steps = 0

        # Diversity constraints
        self.diversity_weight = diversity_weight
        self.min_usage_pct = min_usage_pct

        # Warmup: force round-robin exploration
        self.warmup_fraction = warmup_fraction
        self.episode_step = 0
        self.episode_length = None  # set externally or inferred

    # ------------------------------------------------------------------ #
    #  Episode lifecycle                                                  #
    # ------------------------------------------------------------------ #

    def reset_episode(self, episode_length=None):
        """Reset per-episode state while preserving the learned policy."""
        self.episode_step = 0
        self.episode_length = episode_length
        self.action_counts = Counter({0: 0, 1: 0, 2: 0})
        self.total_steps = 0

    # ------------------------------------------------------------------ #
    #  Action selection                                                   #
    # ------------------------------------------------------------------ #

    def _ucb_bonus(self):
        """Compute UCB exploration bonus for each action."""
        bonuses = torch.zeros(NUM_ACTIONS)
        for a in range(NUM_ACTIONS):
            n_a = max(self.action_counts[a], 1)
            bonuses[a] = self.ucb_c * math.sqrt(math.log(max(self.total_steps, 1) + 1) / n_a)
        return bonuses

    def _cosine_epsilon(self):
        """Cosine annealing epsilon: stays high early, decays smoothly."""
        if self.episode_length is None or self.episode_length == 0:
            return self.epsilon_start
        progress = min(self.episode_step / max(self.episode_length, 1), 1.0)
        return self.epsilon_min + 0.5 * (self.epsilon_start - self.epsilon_min) * (
            1 + math.cos(math.pi * progress)
        )

    def _in_warmup(self):
        if self.episode_length is None:
            return self.episode_step < 6  # fallback: first 6 steps round-robin
        return self.episode_step < int(self.warmup_fraction * self.episode_length)

    def select_action(self, state):
        self.total_steps += 1
        self.episode_step += 1
        self.epsilon = self._cosine_epsilon()

        # --- WARMUP: force round-robin across all resolutions ---
        if self._in_warmup():
            action = (self.episode_step - 1) % NUM_ACTIONS
            self.action_counts[action] += 1
            logits = self.policy(state)
            probs = torch.softmax(logits, dim=0)
            return action, probs[action], probs

        logits = self.policy(state)
        probs = torch.softmax(logits, dim=0)

        # Add UCB bonus to logits for exploration
        ucb = self._ucb_bonus()
        augmented = probs + 0.1 * ucb  # soft blend
        augmented = augmented / augmented.sum()

        # Epsilon-greedy with cosine-annealed epsilon
        if torch.rand(1).item() < self.epsilon:
            # Prefer under-explored actions
            inv_counts = torch.tensor(
                [1.0 / max(self.action_counts[a], 1) for a in range(NUM_ACTIONS)]
            )
            explore_probs = inv_counts / inv_counts.sum()
            action = torch.multinomial(explore_probs, 1).item()
        else:
            action = torch.multinomial(augmented, 1).item()

        self.action_counts[action] += 1
        return action, probs[action], probs

    # ------------------------------------------------------------------ #
    #  Diversity metrics                                                  #
    # ------------------------------------------------------------------ #

    def get_diversity_stats(self):
        """Return resolution usage fractions and diversity score."""
        total = sum(self.action_counts.values())
        if total == 0:
            return {"low": 0.0, "medium": 0.0, "high": 0.0, "diversity_score": 0.0}

        fracs = {}
        for a in range(NUM_ACTIONS):
            fracs[RESOLUTION_MAP[a]] = self.action_counts[a] / total

        # Diversity score: 1 - max deviation from uniform (1/3)
        uniform = 1.0 / NUM_ACTIONS
        max_dev = max(abs(f - uniform) for f in fracs.values())
        diversity_score = 1.0 - max_dev * NUM_ACTIONS  # in [0, 1]

        fracs["diversity_score"] = max(0.0, diversity_score)
        return fracs

    def _diversity_penalty(self):
        """Penalty when any resolution is under min_usage_pct."""
        total = sum(self.action_counts.values())
        if total < NUM_ACTIONS * 3:
            return 0.0  # too early to penalize

        penalty = 0.0
        for a in range(NUM_ACTIONS):
            usage = self.action_counts[a] / total
            if usage < self.min_usage_pct:
                penalty += (self.min_usage_pct - usage) * 10.0  # steep penalty
        return penalty

    # ------------------------------------------------------------------ #
    #  Policy update                                                      #
    # ------------------------------------------------------------------ #

    def update(self, reward, log_prob, probs):
        # Diversity penalty (negative reward for imbalanced usage)
        div_penalty = self._diversity_penalty()

        # Entropy regularization (encourage spread of policy)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8))

        # UCB reward bonus for under-explored actions
        ucb = self._ucb_bonus()
        exploration_bonus = ucb.mean().item() * 0.05

        # Adjusted reward
        adjusted_reward = reward + exploration_bonus - self.diversity_weight * div_penalty

        # Loss = -reward * log_prob - entropy_bonus
        loss = -adjusted_reward * torch.log(log_prob + 1e-8) - 0.02 * entropy
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
