"""
acados WindowSolver for Hartley's invariant moving-horizon window via the shared outer Gauss-Newton loop.
Executes one zero-tolerance single-iteration acados SQP step from zero increments and multipliers per outer step so
HPIPM solves the exact linearized stage QP at the current states.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.inference.acados.stages import AT_THE_CAP, StageSolver
from legged_estimation.inference.gn_loop import solve_hartley
from legged_estimation.inference.policies import Converged, Fixed, P3
from legged_estimation.inference.protocol import Solution
from legged_estimation.problems.hartley.window import HartleyWindow


@dataclass(frozen=True)
class AcadosHartleyOptions:
    """Outer Gauss-Newton stopping policy configuration for AcadosHartley."""

    policy: Converged | P3 | Fixed  # when the outer loop stops


class AcadosHartley:
    """Hartley WindowSolver backend solving each outer Gauss-Newton QP subproblem with one acados HPIPM step."""

    def __init__(self) -> None:
        self.solvers: dict[tuple[int, int], StageSolver] = {}

    def _solver(self, slots: int, n: int) -> StageSolver:
        if (slots, n) not in self.solvers:
            self.solvers[(slots, n)] = StageSolver("hartley", slots, n)
            self.solvers[(slots, n)].options(1, 0.0)
        return self.solvers[(slots, n)]

    def qp(self, slots: int, n: int, parameters: np.ndarray, p_global: np.ndarray) -> np.ndarray:
        """
        Solves one linearized stagewise QP subproblem via a single zero-tolerance acados SQP iteration.
        Args:
            - slots: total robot contact slots M
            - n: number of states in the window
            - parameters: per-stage packed parameter array, shape (n, np)
            - p_global: packed arrival parameter vector, shape (npg,)
        Returns:
            - z: scaled per-node tangent increments, shape (n, 15 + 3 * slots)
        Raises:
            - np.linalg.LinAlgError: if acados does not return AT_THE_CAP (status 2) after one SQP step
        """
        solver = self._solver(slots, n)
        status = solver.solve(parameters, p_global)
        if status != AT_THE_CAP:
            raise np.linalg.LinAlgError(f"acados's status {status}")
        return solver.x.reshape(n, -1)  # (n, 15 + 3 * slots)

    def solve(self, problem: HartleyWindow, options: AcadosHartleyOptions) -> Solution:
        """
        Solves a HartleyWindow via outer Gauss-Newton iterations backed by self.qp.
        Args:
            - problem: warm-started HartleyWindow
            - options: outer-loop stopping policy configuration
        Returns:
            - solution: Solution with updated HartleyWindow and per-step norms (newest_covariance deferred)
        """
        return solve_hartley(problem, options.policy, self.qp)
