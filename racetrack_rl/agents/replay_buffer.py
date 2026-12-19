"""Fixed-capacity replay for vector observations."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Transition:
    obs: np.ndarray
    action: int
    reward: float
    next_obs: np.ndarray
    terminated: bool
    truncated: bool = False


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, seed: int = 0):
        if capacity <= 0 or obs_dim <= 0:
            raise ValueError("capacity and obs_dim must be positive")
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.rng = np.random.default_rng(seed)
        self.position = 0
        self.size = 0
        self.obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.empty_like(self.obs)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.bool_)
        self.truncated = np.empty(capacity, dtype=np.bool_)

    def __len__(self) -> int:
        return self.size

    def add(self, transition: Transition) -> None:
        obs = np.asarray(transition.obs, dtype=np.float32)
        next_obs = np.asarray(transition.next_obs, dtype=np.float32)
        if obs.shape != (self.obs_dim,) or next_obs.shape != (self.obs_dim,):
            raise ValueError("Unexpected observation shape")
        i = self.position
        self.obs[i], self.next_obs[i] = obs, next_obs
        self.actions[i], self.rewards[i] = transition.action, transition.reward
        self.terminated[i], self.truncated[i] = transition.terminated, transition.truncated
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if not 0 < batch_size <= self.size:
            raise ValueError("Invalid batch size")
        idx = self.rng.choice(self.size, batch_size, replace=False)
        return {name: getattr(self, name)[idx] for name in
                ("obs", "actions", "rewards", "next_obs", "terminated", "truncated")}
