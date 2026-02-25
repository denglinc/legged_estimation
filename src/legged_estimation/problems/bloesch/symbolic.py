r"""
Symbolic OCP stages of Bloesch's sliding-window MHE for Fatrop and acados over scaled increments:

    e^f = W^f e_j(x_j, x_{j+1}),  e^y = W^y (y - R^\top (p_c - p)),  e^0 = W_0 \xi(x_s, x^a) + c_0
"""

from __future__ import annotations

import casadi as ca

from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.bloesch import symbolic as bsym
from legged_estimation.problems.bloesch.packing import stage_layout, transition_pattern
from legged_estimation.problems.symbolic import Stages, lower_triangular


def arrival_columns(m: int) -> int:
    return bs.dim(m) + 1


def _transition_whitener(wf: ca.SX, m: int) -> ca.SX:
    """
    Reconstructs a symbolic transition whitener matrix from its 39 + 3 * m structural non-zeros.
    Args:
        - wf: packed structural whitener entries, shape (39 + 3 * m,)
        - m: number of contacts
    Returns:
        - W: sparse symbolic transition whitener, shape (15 + 3 * m, 15 + 3 * m)
    """
    W = ca.SX(bs.dim(m), bs.dim(m))
    for q, (row, col) in enumerate(transition_pattern(m)):
        W[int(row), int(col)] = wf[q]
    return W


def stages(m: int) -> Stages:
    r"""
    Builds symbolic OCP stage residuals y_k = (W^f e_k(x_k, x_{k+1}), W^y e^y_k(x_k)) with x_k = \bar x_k \boxplus
    (s \circ z) and invariant arrival residual W_0 \xi(x_0) + c_0.
    Args:
        - m: number of contacts
    Returns:
        - window_stages: Stages symbolic expressions matching packing.stage_layout
    """
    n, z, nxi = bs.dim(m), bs.packed(m), arrival_columns(m)
    r = bsym.build_residuals(m)
    layout = stage_layout(m)
    dz, dv = ca.SX.sym("z", n), ca.SX.sym("v", n)
    p = ca.SX.sym("p", layout["s"].stop)
    pg = ca.SX.sym("p_global", z + n * nxi + n)
    x0, x1, imu, wf, y, wy, s = (p[layout[name]] for name in ("x0", "x1", "imu", "wf", "y", "wy", "s"))
    anchor, W0, c0 = pg[:z], ca.reshape(pg[z : z + n * nxi], n, nxi), pg[z + n * nxi :]
    d0, d1 = s * dz, s * dv
    transition = ca.mtimes(_transition_whitener(wf, m), r.transition(x0, x1, d0, d1, imu[0:3], imu[3:6], imu[6]))
    kinematic = ca.mtimes(lower_triangular(wy, 3 * m), r.kinematic(x0, d0, y))
    arrival = ca.mtimes(W0, r.arrival(x0, d0, anchor)) + c0
    middle = ca.vertcat(transition, kinematic)
    return Stages(dz, dv, p, pg, ca.vertcat(arrival, middle), middle, kinematic, ca.vertcat(arrival, kinematic))
