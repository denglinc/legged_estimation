r"""
Fatrop exact-Hessian NLP WindowSolver for Bloesch's moving-horizon window over curvature-scaled tangent increments
\delta = s \circ z with filter line search and inertia correction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import casadi as ca
import numpy as np

from legged_estimation.inference.fatrop.ocp import run, window_solver
from legged_estimation.inference.protocol import Solution
from legged_estimation.problems.bloesch.packing import stage_parameters, window_scale
from legged_estimation.problems.bloesch.window import BloeschWindow


@dataclass(frozen=True)
class FatropBloeschOptions:
    """Fatrop interior-point tolerance and iteration cap for FatropBloesch."""

    tolerance: float  # Fatrop's tol
    max_iter: int  # Fatrop's max_iter

    def __post_init__(self) -> None:
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be at least 1, got {self.max_iter}")


class FatropBloesch:
    """Bloesch WindowSolver backend caching one CasADi Fatrop solver per (m, n, tolerance, max_iter) tuple."""

    def __init__(self) -> None:
        self.solvers: dict[tuple, ca.Function] = {}

    def _solver(self, m: int, n: int, options: FatropBloeschOptions) -> ca.Function:
        key = (m, n, options.tolerance, options.max_iter)
        if key not in self.solvers:
            from legged_estimation.problems.symbolic import stages

            s = stages("bloesch", m)
            self.solvers[key] = window_solver(f"bloesch_m{m}_n{n}", s.function("stages"), n, s.z.shape[0],
                                              s.p.shape[0], s.p_global.shape[0],
                                              {"tol": options.tolerance, "max_iter": options.max_iter})
        return self.solvers[key]

    def solve(self, problem: BloeschWindow, options: FatropBloeschOptions) -> Solution:
        """
        Solves a BloeschWindow as a structured nonlinear program in Fatrop.
        Args:
            - problem: warm-started BloeschWindow
            - options: Fatrop convergence tolerance and iteration limit
        Returns:
            - solution: Solution with retracted BloeschWindow and Fatrop diagnostics (newest_covariance deferred)
        """
        t0 = time.perf_counter()
        m, n = problem.nodes[0].m, len(problem.nodes)
        s = window_scale(problem)  # (15 + 3m,)
        P, pg = stage_parameters(problem, s)
        z, stats = run(self._solver(m, n, options), n, s.size, P, pg)  # (n, 15 + 3m)
        solved = problem.retract(list(z * s)) if np.all(np.isfinite(z)) else problem  # else keeps the start
        return Solution(solved, f"fatrop:{stats['return_status']}", bool(stats["success"]), int(stats["iter_count"]),
                        None, None, "final", time.perf_counter() - t0)
