"""
Structured stagewise CasADi NLP construction and invocation for the Fatrop nlpsol plugin.
Interleaves node variables (z_0, v_0, ..., z_{n-1}) with dynamics z_{k+1} = v_k and manual OCP structure metadata so
single-node (N = 0) and multi-node windows share one uniform solver interface under single-backend process guards.
"""

from __future__ import annotations

import casadi as ca
import numpy as np

from legged_estimation.inference.native.claim import CLAIMED, claim, release
from legged_estimation.inference.native.guard import check_mapped


def window_nlp(stages: ca.Function, n: int, d: int, n_parameters: int, n_global: int) -> dict:
    """
    Assembles the stagewise least-squares CasADi NLP dictionary for an n-node window.
    Args:
        - stages: CasADi Function (z, v, p, p_global) -> (first, middle, last, alone)
        - n: number of window nodes
        - d: tangent increment dimension per node
        - n_parameters: per-stage parameter dimension
        - n_global: global arrival parameter dimension
    Returns:
        - nlp: CasADi nlpsol dictionary with symbolic keys "x", "f", "g", and "p"
    """
    Z = [ca.SX.sym(f"z{k}", d) for k in range(n)]
    V = [ca.SX.sym(f"v{k}", d) for k in range(n - 1)]
    P, PG = ca.SX.sym("P", n_parameters, n), ca.SX.sym("PG", n_global)
    zero = ca.DM.zeros(d)
    cost, g, x = 0, [], []
    for k in range(n):
        y = stages(Z[k], V[k] if k < n - 1 else zero, P[:, k], PG)
        cost += 0.5 * ca.sumsqr(y[3] if n == 1 else y[0] if k == 0 else y[1] if k < n - 1 else y[2])
        x.append(Z[k])
        if k < n - 1:
            g.append(Z[k + 1] - V[k])
            x.append(V[k])
    return {"x": ca.vertcat(*x), "f": cost, "g": ca.vertcat(*g) if g else ca.SX(0, 1), "p": ca.vertcat(ca.vec(P), PG)}


def window_solver(name: str, stages: ca.Function, n: int, d: int, n_parameters: int, n_global: int,
                  fatrop: dict) -> ca.Function:
    """
    Claims the process for Fatrop and constructs a manually structured CasADi Fatrop nlpsol Function.
    Args:
        - name: CasADi solver name
        - stages: CasADi Function (z, v, p, p_global) -> (first, middle, last, alone)
        - n: number of window nodes
        - d: tangent increment dimension per node
        - n_parameters: per-stage parameter dimension
        - n_global: global arrival parameter dimension
        - fatrop: Fatrop plugin option overrides (e.g. tol, max_iter)
    Returns:
        - solver: compiled CasADi Fatrop nlpsol Function
    """
    fresh = not CLAIMED
    claim("fatrop")
    try:
        check_mapped("fatrop")
    except BaseException:
        if fresh:
            release("fatrop")
        raise
    options = {"structure_detection": "manual", "N": n - 1, "nx": [d] * n, "nu": [d] * (n - 1) + [0], "ng": [0] * n,
               "expand": True, "print_time": False, "fatrop": {"print_level": 0, **fatrop}}
    solver = ca.nlpsol(name, "fatrop", window_nlp(stages, n, d, n_parameters, n_global), options)
    check_mapped("fatrop")
    return solver


def run(solver: ca.Function, n: int, d: int, parameters: np.ndarray, p_global: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Evaluates a Fatrop window solver from zero primal increments and extracts the per-node scaled solution z.
    Args:
        - solver: CasADi Fatrop nlpsol Function from window_solver
        - n: number of window nodes
        - d: tangent increment dimension per node
        - parameters: per-stage parameter array, shape (n, n_parameters)
        - p_global: global arrival parameter vector, shape (n_global,)
    Returns:
        - z: scaled per-node tangent increments, shape (n, d)
        - stats: CasADi solver statistics dictionary (success, return_status, iter_count)
    """
    p = np.concatenate([np.asarray(parameters, dtype=float).ravel(), np.asarray(p_global, dtype=float).ravel()])
    out = solver(x0=np.zeros(n * d + (n - 1) * d), p=p, lbg=0.0, ubg=0.0)
    x = np.asarray(out["x"]).ravel()
    return np.array([x[2 * d * k : 2 * d * k + d] for k in range(n)]), solver.stats()  # (n, d)
