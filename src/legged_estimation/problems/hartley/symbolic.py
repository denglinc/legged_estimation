r"""
Symbolic OCP stages of Hartley's sliding-window MHE for Fatrop and acados in the fixed M-slot layout:

    e^f = (W_{bb} (\phi, \rho_v, \rho_p, b_{j+1} - b_j), W_i \rho_{c_i})
    e^y = W^y (y - R^\top (p_c - p))
    e^0 = e_0 + W_0 \delta_0

Inactive slots carry zero factor weights and unit regularization on their increments so they remain identically zero.
"""

from __future__ import annotations

import casadi as ca

from legged_estimation.models.hartley import symbolic as hsym
from legged_estimation.problems.hartley.slots import BASE_COLUMNS, stage_layout
from legged_estimation.problems.symbolic import Stages, lower_triangular


def transition_whitener(wbb: ca.SX, wf: ca.SX, m: int) -> ca.SX:
    """
    Reconstructs a symbolic transition whitener in the m-slot tangent from packed lower-triangular base-bias and
    per-slot blocks.
    Args:
        - wbb: packed lower triangle of 15x15 base-and-bias whitener block, shape (120,)
        - wf: packed lower triangles of m 3x3 slot whitener blocks, shape (6 * m,)
        - m: number of contact slots
    Returns:
        - W: symbolic lower-triangular transition whitener, shape (15 + 3 * m, 15 + 3 * m)
    """
    n = 15 + 3 * m
    base = [*range(BASE_COLUMNS), *range(BASE_COLUMNS + 3 * m, n)]
    Wbb = lower_triangular(wbb, 15)
    W = ca.SX(n, n)
    for p, row in enumerate(base):
        for q, col in enumerate(base[: p + 1]):
            W[row, col] = Wbb[p, q]
    for i in range(m):
        Wi = lower_triangular(wf[6 * i : 6 * i + 6], 3)
        rows = slice(BASE_COLUMNS + 3 * i, BASE_COLUMNS + 3 + 3 * i)
        W[rows, rows] = Wi
    return W


def stages(m: int) -> Stages:
    r"""
    Builds symbolic OCP stage residuals y_k = (W^f e_k(x_k, x_{k+1}), W^y e^y_k(x_k), f_k \circ z_{slots}) in the m-slot
    layout with linearized anchor-frozen arrival residual e_0 + W_0 (s_0 \circ z).
    Args:
        - m: total number of contact slots per state
    Returns:
        - window_stages: Stages symbolic expressions matching slots.stage_layout
    """
    n = 15 + 3 * m
    r = hsym.build_residuals(m)
    layout = stage_layout(m)
    dz, dv = ca.SX.sym("z", n), ca.SX.sym("v", n)
    p, pg = ca.SX.sym("p", layout["free"].stop), ca.SX.sym("p_global", n + n * n)
    x0, x1, imu, wbb, wf, y, wy, s0, s1, free = (p[layout[name]] for name in ("x0", "x1", "imu", "wbb", "wf", "y", "wy",
                                                                               "s0", "s1", "free"))
    e0, W0 = pg[:n], ca.reshape(pg[n:], n, n)
    d0, d1 = s0 * dz, s1 * dv
    transition = ca.mtimes(transition_whitener(wbb, wf, m), r.transition(x0, x1, d0, d1, imu[0:3], imu[3:6], imu[6]))
    kinematic = ca.mtimes(lower_triangular(wy, 3 * m), r.kinematic(x0, d0, y))
    held = ca.vertcat(*[free[i] * dz[BASE_COLUMNS + 3 * i : BASE_COLUMNS + 3 + 3 * i] for i in range(m)])
    arrival = e0 + ca.mtimes(W0, d0)
    own = ca.vertcat(kinematic, held)
    middle = ca.vertcat(transition, own)
    return Stages(dz, dv, p, pg, ca.vertcat(arrival, middle), middle, own, ca.vertcat(arrival, own))
