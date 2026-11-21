"""Online observation normalization with checkpointable population moments."""

from __future__ import annotations

import math

import numpy as np


class RunningNorm:
    """Welford running moments accumulated in float64.

    Normalization never updates the moments. Data can have leading batch and
    time dimensions, and a single update can contribute one or many samples.
    """

    def __init__(self, shape: int | tuple[int, ...], clip: float = 10.0):
        self.shape = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(shape)
        if not self.shape or min(self.shape) <= 0:
            raise ValueError("normalization shape must have positive dimensions")
        self.clip = float(clip)
        if not math.isfinite(self.clip) or self.clip <= 0:
            raise ValueError("normalization clip must be positive and finite")
        self.count = 0
        self.mean = np.zeros(self.shape, dtype=np.float64)
        self.m2 = np.zeros(self.shape, dtype=np.float64)

    def _check_shape(self, array: np.ndarray) -> None:
        if array.shape[-len(self.shape):] != self.shape:
            raise ValueError(f"expected values with trailing shape {self.shape}, got {array.shape}")

    def update(self, value) -> None:
        array = np.asarray(value, dtype=np.float64)
        self._check_shape(array)
        rows = array.reshape(-1, *self.shape)
        n = len(rows)
        if n == 0:
            return
        if n == 1:
            batch_mean = rows[0]
            batch_m2 = 0.0
        else:
            batch_mean = rows.mean(axis=0)
            centered = rows - batch_mean
            batch_m2 = np.square(centered).sum(axis=0)
        total = self.count + n
        delta = batch_mean - self.mean
        self.m2 += batch_m2 + np.square(delta) * (self.count * n / total)
        self.mean += delta * (n / total)
        self.count = total

    @property
    def variance(self) -> np.ndarray:
        if self.count == 0:
            return np.ones(self.shape, dtype=np.float64)
        return np.maximum(self.m2 / self.count, 0.0)

    def normalize(self, value) -> np.ndarray:
        array = np.asarray(value, dtype=np.float32)
        self._check_shape(array)
        inv_std = (1.0 / np.sqrt(self.variance + 1e-8)).astype(np.float32)
        centered = (array - self.mean.astype(np.float32)) * inv_std
        return np.clip(centered, -self.clip, self.clip)

    def state_dict(self) -> dict:
        return {
            "shape": self.shape,
            "clip": self.clip,
            "count": self.count,
            "mean": self.mean.copy(),
            "m2": self.m2.copy(),
        }

    def load_state_dict(self, state: dict) -> None:
        if tuple(state["shape"]) != self.shape or float(state["clip"]) != self.clip:
            raise ValueError("normalization state does not match configuration")
        count = int(state["count"])
        mean = np.asarray(state["mean"], dtype=np.float64)
        m2 = np.asarray(state["m2"], dtype=np.float64)
        if count < 0 or mean.shape != self.shape or m2.shape != self.shape:
            raise ValueError("invalid normalization state")
        if not (np.isfinite(mean).all() and np.isfinite(m2).all()) or np.any(m2 < 0):
            raise ValueError("nonfinite or negative normalization moments")
        self.count = count
        self.mean[...] = mean
        self.m2[...] = m2
