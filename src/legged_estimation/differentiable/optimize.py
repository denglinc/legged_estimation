r"""
Euclidean trust-region Levenberg-Marquardt optimizer on orthonormal log-variance coordinates \phi.
Solves (J^\top J + \lambda I) p = -J^\top r subject to ||p||_2 <= \Delta <= max_step without diagonal Marquardt
rescaling so weakly observable directions do not dominate step lengths.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import NamedTuple

import numpy as np


class History(NamedTuple):
    """Accepted iterate trajectory recording coordinates, half-mean-square loss, elapsed seconds, and evaluations."""

    phi: list[np.ndarray]
    loss: list[float]
    seconds: list[float]
    evaluations: list[int]
    note: str


def trust_step(H: np.ndarray, g: np.ndarray, radius: float) -> tuple[np.ndarray, float]:
    r"""
    Minimizes g^\top p + 1/2 p^\top H p subject to ||p||_2 <= \Delta via eigendecomposition and log-\lambda bisection.
    Args:
        - H: symmetric positive-semidefinite Gauss-Newton matrix, shape (q, q)
        - g: gradient vector J^\top r, shape (q,)
        - radius: Euclidean trust-region radius \Delta
    Returns:
        - p: trust-region step vector, shape (q,)
        - lam: non-negative Levenberg-Marquardt damping parameter \lambda
    """
    w, V = np.linalg.eigh(H)
    w = np.maximum(w, 0.0)
    b = V.T @ g
    floor = 1e-14 * max(float(w[-1]), 1e-300)

    def step(lam: float) -> np.ndarray:
        return -V @ (b / (w + lam))

    inside = step(floor)
    if np.linalg.norm(inside) <= radius:
        return inside, 0.0
    lo, hi = math.log(floor), math.log(max(float(np.linalg.norm(g)) / radius, 2 * floor))  # |s(e^hi)| <= radius
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if np.linalg.norm(step(math.exp(mid))) > radius:
            lo = mid
        else:
            hi = mid
    return step(math.exp(hi)), math.exp(hi)


def lm(residual_and_jacobian: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
       residual: Callable[[np.ndarray], np.ndarray], phi0: np.ndarray, basis: np.ndarray, max_iterations: int = 30,
       max_step: float = 2.0, radius: float = 1.0, tolerance: float = 1e-7,
       log: Callable[[str], None] | None = None, stall: tuple[int, float] | None = None,
       trial_jacobian: bool = False) -> History:
    """
    Optimizes 1/(2m) ||r(phi)||_2^2 via Euclidean trust-region Levenberg-Marquardt.
    Args:
        - residual_and_jacobian: callable mapping phi of shape (q,) to (r of shape (m,), J of shape (m, q))
        - residual: callable mapping phi of shape (q,) to trial residual r of shape (m,)
        - phi0: initial reduced coordinate vector, shape (q,)
        - basis: column-orthonormal embedding into trained log-variances, shape (p, q)
        - max_iterations: maximum accepted steps after initial evaluation
        - max_step: upper bound on trust-region radius
        - radius: initial trust-region radius
        - tolerance: relative loss reduction stopping threshold
        - log: optional per-iteration logging callback
        - stall: optional (window, drop) stopping rule when relative drop over window steps is below drop
        - trial_jacobian: whether to evaluate trial points via residual_and_jacobian and reuse accepted Jacobians
    Returns:
        - history: History of accepted iterates, losses, wall-clock times, and evaluation counts
    """
    q = basis.shape[1]
    if not np.allclose(basis.T @ basis, np.eye(q), atol=1e-12):
        raise ValueError("the basis's columns must be orthonormal")
    t0 = time.perf_counter()
    phi = np.asarray(phi0, dtype=float)
    r, J = residual_and_jacobian(phi)
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(J))):
        raise ValueError("residual and Jacobian must be finite at phi0")
    m = len(r)
    loss = 0.5 * float(r @ r) / m
    hist = History([phi.copy()], [loss], [time.perf_counter() - t0], [1], "lm")
    evals = 1
    for _ in range(max_iterations):
        g, H = J.T @ r, J.T @ J  # (q,), (q, q)
        while True:
            step, lam = trust_step(H, g, radius)
            length = float(np.linalg.norm(step))
            predicted = -(g @ step + 0.5 * step @ H @ step) / m
            if trial_jacobian:
                trial, trial_J = residual_and_jacobian(phi + step)
                finite = bool(np.all(np.isfinite(trial)) and np.all(np.isfinite(trial_J)))
            else:
                trial = residual(phi + step)
                finite = bool(np.all(np.isfinite(trial)))
            evals += 1
            trial_loss = 0.5 * float(trial @ trial) / m if finite else math.inf
            ratio = (loss - trial_loss) / max(predicted, 1e-300)
            if ratio < 0.25:
                radius = 0.25 * length
            elif ratio > 0.75 and length > 0.99 * radius:
                radius = min(2.0 * radius, max_step)
            if trial_loss < loss or radius < 1e-8:
                break
        if not trial_loss < loss:  # no lower loss within a radius of 1e-8: a minimum to the model's accuracy
            if log is not None:
                log(f"lm: no step lowers the loss (radius {radius:.1e}); stopped")
            break
        relative = (loss - trial_loss) / loss
        next_phi = phi + step
        if trial_jacobian:
            r_new, J_new = trial, trial_J
        else:
            r_new, J_new = residual_and_jacobian(next_phi)
            evals += 1
            if not (np.all(np.isfinite(r_new)) and np.all(np.isfinite(J_new))):
                if log is not None:
                    log("lm: non-finite residual or Jacobian at accepted step; stopped")
                break
        phi, r, J = next_phi, r_new, J_new
        loss = 0.5 * float(r @ r) / m
        hist.phi.append(phi.copy())
        hist.loss.append(loss)
        hist.seconds.append(time.perf_counter() - t0)
        hist.evaluations.append(evals)
        if log is not None:
            log(f"lm {len(hist.loss) - 1}: loss {loss:.6g} step {length:.3f} lambda {lam:.2e} radius {radius:.3f} "
                f"ratio {ratio:.2f} ({time.perf_counter() - t0:.0f} s)")
        if relative < tolerance:
            break
        if stall is not None and len(hist.loss) > stall[0] and loss > (1.0 - stall[1]) * hist.loss[-1 - stall[0]]:
            if log is not None:
                log(f"lm: the loss fell by less than {stall[1]:.0e} over the last {stall[0]} steps; stopped")
            break
    return hist
