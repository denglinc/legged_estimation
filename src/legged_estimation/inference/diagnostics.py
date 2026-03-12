r"""
Window solver stationarity diagnostics and exact-Hessian Newton polishing.
Evaluates curvature-scaled normal-equation residuals max_i |(A^\top e)_i| / sqrt(\Lambda_ii), assembles dense window
Jacobians, and polishes cost-based window solutions to machine precision via Cholesky-backed Newton steps.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

from legged_estimation.problems.protocol import FactorBlock, WindowProblem

CURVATURE_FLOOR = 1e-8  # of a node's largest curvature, for a coordinate without information
POLISH_TOL = 1e-11  # a Newton step in the metric below this ends a polish
POLISH_STEPS = 8  # the cap on a polish
POLISH_STALL = 0.1  # a Newton step that no longer shrinks tenfold ends a polish: it is at its rounding
def scaled_gradient(blocks: list[FactorBlock], dims: list[int]) -> float:
    r"""
    Evaluates max_i |(A^\top e)_i| / sqrt(\Lambda_ii) with \Lambda_ii floored at CURVATURE_FLOOR * max_j \Lambda_jj.
    Args:
        - blocks: linearized window factor blocks
        - dims: tangent dimension of each window node
    Returns:
        - max_ratio: maximum curvature-normalized stationarity residual across all coordinates
    """
    g = [np.zeros(d) for d in dims]
    diag = [np.zeros(d) for d in dims]
    for b in blocks:
        for j, J in zip(b.nodes, b.J):
            g[j] += J.T @ b.e
            diag[j] += np.sum(J**2, axis=0)
    return float(np.max([np.max(np.abs(gj) / np.sqrt(np.maximum(dg, CURVATURE_FLOOR * max(dg.max(), 1e-300))))
                         for gj, dg in zip(g, diag)]))


def stack(blocks: list[FactorBlock], dims: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """
    Assembles linearized factor blocks into a single dense Jacobian matrix and stacked residual vector.
    Args:
        - blocks: linearized window factor blocks
        - dims: tangent dimension of each window node
    Returns:
        - A: stacked dense whitened Jacobian, shape (n_rows, sum(dims))
        - e: stacked whitened residual vector, shape (n_rows,)
    """
    offsets = np.concatenate([[0], np.cumsum(dims)])
    A = np.zeros((sum(len(b.e) for b in blocks), offsets[-1]))
    row = 0
    for b in blocks:
        for j, J in zip(b.nodes, b.J):
            A[row : row + len(b.e), offsets[j] : offsets[j + 1]] = J
        row += len(b.e)
    return A, np.concatenate([b.e for b in blocks])


def _split(delta: np.ndarray, dims: list[int]) -> list[np.ndarray]:
    return np.split(delta, np.cumsum(dims)[:-1])


def newton_step(problem: WindowProblem) -> tuple[object, float]:
    r"""
    Takes one exact-Hessian Newton step, falling back to dense QR Gauss-Newton when the Hessian is indefinite.
    Args:
        - problem: cost-based WindowProblem supporting exact_hessian()
    Returns:
        - problem_next: retracted WindowProblem after the step
        - norm: step length ||A \delta||_2 in the window's whitened metric
    """
    A, e = stack(problem.linearize(), problem.tangent_dims)
    g = A.T @ e
    try:
        L = np.linalg.cholesky(problem.exact_hessian())
        delta = -solve_triangular(L.T, solve_triangular(L, g, lower=True), lower=False)
    except np.linalg.LinAlgError:
        Q, R = np.linalg.qr(A)
        delta = solve_triangular(R, -(Q.T @ e))
    return problem.retract(_split(delta, problem.tangent_dims)), float(np.linalg.norm(A @ delta))


def newton_polish(problem: WindowProblem, tol: float = POLISH_TOL,
                  max_steps: int = POLISH_STEPS) -> tuple[object, list[float]]:
    r"""
    Polishes a near-optimal window iterate with Newton steps until ||A \delta||_2 <= tol or tenfold contraction stalls.
    Args:
        - problem: cost-based WindowProblem near a local minimizer
        - tol: stopping threshold on ||A \delta||_2
        - max_steps: maximum number of Newton iterations
    Returns:
        - polished: polished WindowProblem
        - norms: sequence of metric step norms ||A \delta||_2 per iteration
    """
    steps: list[float] = []
    for _ in range(max_steps):
        problem, norm = newton_step(problem)
        steps.append(norm)
        if norm <= tol or (len(steps) > 1 and norm > POLISH_STALL * steps[-2]):
            break
    return problem, steps
