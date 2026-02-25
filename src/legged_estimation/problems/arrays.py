r"""
A window's raw data, the flat form the C++ kernel's bindings take and give back. It holds what a solver needs to
evaluate the factors at its own iterates: states, readings, measurements, frozen whiteners and the arrival; never
residuals at an iterate, only step_prior's frozen linear models. Row and column orders are those of the family's window
(problems/bloesch/window.py, problems/hartley/window.py), which also give the inverse, window_from_arrays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WindowArrays:
    """Flat array serialization of a sliding-window MHE problem across node and interval sequences."""

    family: str  # "bloesch" or "hartley"
    states: list[np.ndarray]  # packed state per node, shape (21 + 3 * m_j,)
    legs: list[tuple[int, ...]]  # robot contact index of each column per node
    anchor: np.ndarray  # packed arrival anchor state, shape (21 + 3 * m_a,)
    anchor_legs: tuple[int, ...]  # robot contact indices of the anchor
    W0: np.ndarray  # arrival square-root information, shape (r, q)
    S0: np.ndarray  # active coordinate indices of xi, shape (q,)
    c0: np.ndarray  # arrival residual offset, shape (r,)
    kinematic_linearization: str  # Hartley: "current" or "step_prior"; Bloesch: "current"
    imu: list[tuple[np.ndarray, np.ndarray, float]]  # (a, w, dt) per interval; a and w shape (3,)
    transition_legs: list[tuple[int, ...]]  # active contact indices per transition
    W_transition: list[np.ndarray]  # transition whitener per interval, shape (15 + 3 * m_t, 15 + 3 * m_t)
    y: list[np.ndarray | None]  # body-frame contact points per node, shape (M, 3), or None
    measured: list[tuple[int, ...] | None]  # measured contact indices per node, or None
    placed: list[tuple[int, ...] | None]  # newly added contact indices per node (Hartley), or None
    W_kinematic: list[np.ndarray | None]  # stacked kinematic whitener per node, shape (3 * k, 3 * k), or None
    frozen: list[list | None]  # Hartley step_prior tuples (leg, e0, J0, packed x_lin, legs), or None
