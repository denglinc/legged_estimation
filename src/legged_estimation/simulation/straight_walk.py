r"""
Streaming constant-velocity straight trot generator for long-horizon yaw-to-position drift evaluation:

    a = -g + n_a,  w = n_w
    y_i = R^\top (c_i - p) + n_y
    correct = C_k and C_{k-1},  remove = C_{k-1} and not C_k,  add = C_k and not C_{k-1}

Chunks support variable interval durations dt (modeling sample jitter or dropped samples).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.models.sensors import GRAVITY_W, ImuNoise
from legged_estimation.simulation.layout import load_synthetic

READING_FLOOR = 1e-3  # floor fraction of nominal dt when scaling discrete IMU noise std


@dataclass(frozen=True)
class WalkChunk:
    """Batch of n consecutive IMU and kinematic samples from a StraightWalk."""

    a: np.ndarray  # specific force readings in B, in m/s^2, shape (n, 3)
    w: np.ndarray  # angular rate readings in B, in rad/s, shape (n, 3)
    dt: np.ndarray  # interval durations in s, shape (n,)
    y: np.ndarray  # body-frame contact measurements in m, shape (n, 4, 3)
    contact: np.ndarray  # detected contact flags, shape (n, 4)


class StraightWalk:
    """Stateful chunked generator of a constant-velocity straight quadruped trot."""

    def __init__(self, hz: float, speed_mps: float, imu: ImuNoise, R_contact: np.ndarray, seed: int,
                 start: np.ndarray | None = None) -> None:
        """
        Initializes the straight-walk generator state, Cholesky measurement factors, and RNG.
        Args:
            - hz: nominal sampling rate in Hz
            - speed_mps: constant forward velocity along world x in m/s
            - imu: continuous-time IMU noise densities
            - R_contact: per-contact kinematic covariance matrices in m^2, shape (4, 3, 3)
            - seed: random generator seed
            - start: initial world base position in m, shape (3,), or None for [0, 0, height]
        """
        layout = load_synthetic().straight_walk
        self.hips, self.height = layout.hips, layout.height
        self.pairs = tuple(np.isin(np.arange(len(layout.hips)), group) for group in layout.trot)
        self.dt, self.imu, self.rng = 1.0 / hz, imu, np.random.default_rng(seed)
        self.v = np.array([speed_mps, 0.0, 0.0])
        self.phase = int(round(layout.phase_s * hz))
        self.L = np.linalg.cholesky(R_contact)  # (4, 3, 3)
        self.p = np.array([0.0, 0.0, self.height]) if start is None else np.asarray(start, dtype=float).copy()
        self.k = 0
        self.feet = np.zeros((4, 3))

    def _place(self, contact: np.ndarray) -> None:
        if self.k % self.phase == 0:
            for i in np.flatnonzero(contact):
                self.feet[i] = self.p + self.hips[i] + self.v * self.dt * self.phase / 2.0
                self.feet[i, 2] = self.p[2] - self.height

    def first(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Places the initial trot pair and draws the first sample's kinematic measurements and contact flags.
        Returns:
            - y: initial body-frame contact positions in m, shape (4, 3)
            - contact: initial contact flags, shape (4,)
        """
        contact = self.pairs[0]
        self._place(contact)
        return self._measure(contact), contact

    def _measure(self, contact: np.ndarray) -> np.ndarray:
        """
        Draws noisy body-frame contact measurements at the current base position.
        Args:
            - contact: active contact flags, shape (4,)
        Returns:
            - y: noisy body-frame contact positions in m, shape (4, 3)
        """
        y = np.zeros((4, 3))
        for i in np.flatnonzero(contact):
            y[i] = self.feet[i] - self.p
        return y + np.einsum("ijk,ik->ij", self.L, self.rng.normal(size=(4, 3)))  # (4, 3)

    def chunk(self, n: int, dt: np.ndarray | None = None) -> WalkChunk:
        """
        Advances the walk by n intervals and samples IMU and kinematic measurements.
        Args:
            - n: number of intervals to generate
            - dt: custom interval durations in s, shape (n,), or None for nominal 1 / hz
        Returns:
            - walk_chunk: generated WalkChunk of length n
        """
        dt = np.full(n, self.dt) if dt is None else np.asarray(dt, dtype=float)
        sa, sw = np.sqrt(self.imu.sigma2_a), np.sqrt(self.imu.sigma2_w)
        safe = np.maximum(dt, READING_FLOOR * self.dt)[:, None]  # (n, 1)
        a = -GRAVITY_W + self.rng.normal(size=(n, 3)) * sa / np.sqrt(safe)
        w = self.rng.normal(size=(n, 3)) * sw / np.sqrt(safe)
        y, contact = np.zeros((n, 4, 3)), np.zeros((n, 4), dtype=bool)
        for j in range(n):
            self.k += 1
            self.p = self.p + self.v * dt[j]
            contact[j] = self.pairs[(self.k // self.phase) % 2]
            self._place(contact[j])
            y[j] = self._measure(contact[j])
        return WalkChunk(a, w, dt, y, contact)


def contact_events(previous: np.ndarray, chunk: WalkChunk) -> np.ndarray:
    """
    Encodes per-sample (correct, remove, add) contact events of a fresh WalkChunk as bitmasks for the native kernel.
    Args:
        - previous: contact flags immediately preceding the chunk, shape (m,)
        - chunk: WalkChunk of n samples
    Returns:
        - events: bitmask-packed (correct, remove, add) integers per sample, shape (n, 3)
    """
    bits = 1 << np.arange(chunk.contact.shape[1])
    out = np.zeros((len(chunk.dt), 3))
    before = previous
    for j, contact in enumerate(chunk.contact):
        out[j] = (contact & before) @ bits, (before & ~contact) @ bits, (contact & ~before) @ bits
        before = contact
    return out
