"""Non-circular real transition replay for SR-RMA's episode-local history."""

from __future__ import annotations

import numpy as np

from ..common.running_norm import RunningNorm


class SeqReplay:
    """Store each real transition once, then build histories by indexing replay.

    A transition's current history excludes that transition. Row -1 holds
    (next_obs, action) from the previous step of its own episode, if any.
    """

    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        if min(capacity, obs_dim, act_dim) <= 0:
            raise ValueError("capacity and observation/action dimensions must be positive")
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.ptr = 0
        self._episode_start = 0
        self.obs = np.empty((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.empty_like(self.obs)
        self.action = np.empty((capacity, act_dim), dtype=np.float32)
        self.reward = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.uint8)
        self.truncated = np.empty(capacity, dtype=np.uint8)
        self.context = np.empty((capacity, 2), dtype=np.float32)
        self.beta = np.empty(capacity, dtype=np.float32)
        self.gain_on = np.empty(capacity, dtype=np.uint8)
        self.ep_start = np.empty(capacity, dtype=np.int64)
        self.t_in_ep = np.empty(capacity, dtype=np.int32)
        # Populated only at episode-start indices, so same-episode draws do
        # not need to scan the replay or duplicate a bound per transition.
        self._episode_ends = np.empty(capacity, dtype=np.int64)

    _FIELDS = (
        "obs", "next_obs", "action", "reward", "terminated", "truncated",
        "context", "beta", "gain_on", "ep_start", "t_in_ep",
    )

    def __len__(self) -> int:
        return self.ptr

    def add(self, obs, next_obs, action, reward, terminated, truncated, context,
            beta, gain_on) -> None:
        if self.ptr == self.capacity:
            raise OverflowError("sequence replay is full")
        i = self.ptr
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.action[i] = action
        self.reward[i] = reward
        self.terminated[i] = terminated
        self.truncated[i] = truncated
        self.context[i] = context
        self.beta[i] = beta
        self.gain_on[i] = gain_on
        self.ep_start[i] = self._episode_start
        self.t_in_ep[i] = i - self._episode_start
        self.ptr = i + 1
        self._episode_ends[self._episode_start] = self.ptr
        if terminated or truncated:
            self.end_episode()

    def end_episode(self) -> None:
        """Prevent the next append from using a previous reset's history."""
        self._episode_start = self.ptr

    def _indices(self, indices) -> np.ndarray:
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1 or np.any(idx < 0) or np.any(idx >= self.ptr):
            raise IndexError("expected a batch of populated replay indices")
        return idx

    def gather_history(self, indices, L: int = 50, obs_norm: RunningNorm | None = None):
        if L <= 0:
            raise ValueError("history length must be positive")
        idx = self._indices(indices)
        positions = idx[:, None] + np.arange(-L, 0, dtype=np.int64)
        start = self.ep_start[idx, None]
        valid = positions >= start
        safe = np.maximum(positions, start)
        obs = self.next_obs[safe]
        if obs_norm is not None:
            obs = obs_norm.normalize(obs)
        history = np.concatenate((obs, self.action[safe]), axis=-1)
        history[~valid] = 0
        return history

    def sample_same_episode(self, indices, rng: np.random.Generator) -> np.ndarray:
        """Draw a distinct position when possible, or the only one in a singleton."""
        idx = self._indices(indices)
        start = self.ep_start[idx]
        length = self._episode_ends[start] - start
        positions = start + rng.integers(0, np.maximum(length - 1, 1))
        return np.where(length == 1, idx, positions + (positions >= idx))

    def state_dict(self) -> dict:
        # A synchronous checkpoint only needs the populated prefixes and
        # episode bounds at actual start indices. Unused capacity stays out.
        starts = np.flatnonzero(self.t_in_ep[:self.ptr] == 0)
        return {
            "ptr": self.ptr,
            "episode_start": self._episode_start,
            "episode_ends": self._episode_ends[starts],
            "arrays": {name: getattr(self, name)[:self.ptr] for name in self._FIELDS},
        }

    def load_state_dict(self, state: dict) -> None:
        ptr = int(state["ptr"])
        episode_start = int(state["episode_start"])
        if not 0 <= episode_start <= ptr <= self.capacity:
            raise ValueError("invalid replay checkpoint cursor")
        arrays = state["arrays"]
        for name in self._FIELDS:
            dest = getattr(self, name)[:ptr]
            value = np.asarray(arrays[name])
            if dest.shape != value.shape or dest.dtype != value.dtype:
                raise ValueError(f"incompatible replay checkpoint array: {name}")
        starts = np.flatnonzero(np.asarray(arrays["t_in_ep"]) == 0)
        ends = np.asarray(state["episode_ends"])
        expected_ends = np.r_[starts[1:], ptr] if ptr else np.empty(0, dtype=np.int64)
        if (ptr and (not len(starts) or starts[0] != 0)
                or not np.array_equal(ends, expected_ends)
                or (episode_start != ptr and episode_start != starts[-1])):
            raise ValueError("invalid replay checkpoint episode bounds")
        for name in self._FIELDS:
            getattr(self, name)[:ptr] = arrays[name]
        self._episode_ends[starts] = ends
        self.ptr = ptr
        self._episode_start = episode_start
