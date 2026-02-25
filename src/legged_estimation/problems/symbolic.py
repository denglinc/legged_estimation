r"""
Evaluating a residual and its automatic derivative at zero increments, from the Functions of a model's symbolic.py: the
model defines the residual once, and the window takes its Jacobians from it, exact at every step angle; the residual's
Log is exact to rounding below pi - 1e-3 and wrong without an error above it. stages gives the expressions Fatrop and
acados solve, from those same residuals.
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np


def at_zero_increments(fn: ca.Function, increments: tuple[int, ...]) -> ca.Function:
    """
    Wraps a residual Function to evaluate its value and Jacobians w.r.t. the specified increment inputs at zero.
    Args:
        - fn: CasADi residual Function of references, increments, and data
        - increments: input argument indices corresponding to tangent increments
    Returns:
        - fn_zero: CasADi Function of non-increment inputs returning (residual, *jacobians)
    """
    args = [ca.SX.sym(fn.name_in(i), fn.size_in(i)) for i in range(fn.n_in())]
    e = fn(*args)
    if isinstance(e, (tuple, list)):
        e = e[0]
    outputs = [ca.densify(ca.jacobian(e, args[i])) for i in increments]
    full = ca.Function(f"{fn.name()}_full", args, [e, *outputs])
    kept = [a for i, a in enumerate(args) if i not in increments]
    values = [ca.DM.zeros(fn.size_in(i)) if i in increments else args[i] for i in range(fn.n_in())]
    return ca.Function(f"{fn.name()}_at_zero", kept, full(*values))


def curvature_at_zero(fn: ca.Function, increments: tuple[int, ...]) -> ca.Function:
    r"""
    Wraps a residual Function to evaluate the second-order curvature term d(J^\top \lambda)/d\delta of
    1/2 |W r|^2 at zero increments with \lambda = W^\top W r held fixed.
    Args:
        - fn: CasADi residual Function of references, increments, and data
        - increments: input argument indices corresponding to tangent increments
    Returns:
        - fn_curv: CasADi Function of (*non_increment_inputs, lam) returning the stacked curvature matrix
    """
    args = [ca.SX.sym(fn.name_in(i), fn.size_in(i)) for i in range(fn.n_in())]
    e = fn(*args)
    if isinstance(e, (tuple, list)):
        e = e[0]
    d = ca.vertcat(*[args[i] for i in increments])
    lam = ca.SX.sym("lam", e.size1())
    full = ca.Function(f"{fn.name()}_curvature", [*args, lam],
                       [ca.densify(ca.jacobian(ca.mtimes(ca.jacobian(e, d).T, lam), d))])
    kept = [a for i, a in enumerate(args) if i not in increments]
    values = [ca.DM.zeros(fn.size_in(i)) if i in increments else args[i] for i in range(fn.n_in())]
    return ca.Function(f"{fn.name()}_curvature_at_zero", [*kept, lam], [full(*values, lam)])


def lower_triangular(v: ca.SX, n: int) -> ca.SX:
    """
    Unpacks flat tril_indices entries into a symbolic n x n lower-triangular matrix.
    Args:
        - v: packed lower-triangular entries in np.tril_indices order, shape (n * (n + 1) // 2,)
        - n: matrix dimension
    Returns:
        - L: lower-triangular symbolic matrix, shape (n, n)
    """
    out = ca.SX(n, n)
    for q, (r, c) in enumerate(zip(*np.tril_indices(n), strict=True)):
        out[int(r), int(c)] = v[q]
    return out


@dataclass(frozen=True)
class Stages:
    r"""Optimal-control stage expressions (z_{k+1} = v_k, \delta_k = s_k \circ z_k) for Fatrop and acados."""

    z: ca.SX  # node scaled increment, shape (d,)
    v: ca.SX  # next node scaled increment, shape (d,)
    p: ca.SX  # per-stage parameter vector, shape (p_dim,)
    p_global: ca.SX  # arrival parameter vector, shape (pg_dim,)
    first: ca.SX  # y_0: arrival plus oldest node residuals
    middle: ca.SX  # y_k: interior node transition and kinematic residuals
    last: ca.SX  # y_N: newest node unary residuals
    alone: ca.SX  # y_0 for a single-node window (N = 0)

    def function(self, name: str) -> ca.Function:
        """
        Compiles all four stage residual variants into one CasADi Function used to key native solver builds.
        Args:
            - name: CasADi Function name
        Returns:
            - fn: CasADi Function mapping (z, v, p, p_global) -> (first, middle, last, alone)
        """
        return ca.Function(name, [self.z, self.v, self.p, self.p_global], [self.first, self.middle, self.last,
                                                                           self.alone])


def stages(family: str, m: int) -> Stages:
    """
    Builds symbolic stage residual expressions for a given MHE model family and contact count.
    Args:
        - family: model family name ("bloesch" or "hartley")
        - m: total number of robot contacts
    Returns:
        - window_stages: Stages symbolic expressions
    """
    if family == "hartley":
        from legged_estimation.problems.hartley.symbolic import stages as hartley_stages

        return hartley_stages(m)
    if family == "bloesch":
        from legged_estimation.problems.bloesch.symbolic import stages as bloesch_stages

        return bloesch_stages(m)
    raise ValueError(f"no window family {family!r}")


def numeric(fn: ca.Function, *args: np.ndarray | float) -> list[np.ndarray]:
    """
    Evaluates a CasADi Function on numeric inputs and converts outputs to dense NumPy arrays.
    Args:
        - fn: CasADi Function to evaluate
        - args: numeric arrays or scalars passed to fn
    Returns:
        - outputs: list of dense output arrays (single-column vectors flattened to shape (r,))
    """
    arrays = [np.array(v) for v in fn.call([ca.DM(a) for a in args])]
    return [a.ravel() if a.shape[1] == 1 else a for a in arrays]
