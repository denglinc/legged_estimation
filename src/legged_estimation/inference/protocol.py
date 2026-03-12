"""
Common WindowSolver protocol and Solution dataclass decoupling moving-horizon estimators from optimization backends.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from legged_estimation.problems.protocol import WindowProblem


@dataclass(frozen=True)
class Solution:
    """Output of a single moving-horizon window solve including terminal state, diagnostics, and optional covariance."""

    problem: object  # the window at the solver's output
    status: str  # how it stopped
    success: bool  # whether it stopped by its rule
    # the length of step_norms: it counts an abandoned run's failed step, and not a guard's retaken one; for a solver
    # that stops internally, its own count of steps, with a second solve's or the reference's
    iterations: int
    step_norms: tuple[float, ...] | None  # each step in the window metric, or None for a solver that stops internally
    # the newest node's block of Lambda^{-1}; None: reference_gn.newest_covariance(problem)
    newest_covariance: np.ndarray | None
    factorized_at: str  # "final": the covariance is of the output; "last_step": of the last factorization
    seconds: float  # time in the solver, s


class WindowSolver(Protocol):
    """Window optimization backend interface implemented by reference GN, custom C++ GN, Fatrop, and acados."""

    def solve(self, problem: WindowProblem, options: object) -> Solution:
        """
        Solves a WindowProblem from its warm-started node states.
        Args:
            - problem: warm-started WindowProblem instance
            - options: backend-specific solver options
        Returns:
            - solution: Solution containing updated window nodes, solver status, and timing
        """
