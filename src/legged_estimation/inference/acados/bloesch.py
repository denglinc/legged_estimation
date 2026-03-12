r"""
acados full-step Gauss-Newton SQP WindowSolver for Bloesch's moving-horizon window.
Operates in curvature-scaled tangent coordinates \delta = s \circ z anchored at the window's warm start, falling back
to the warm start whenever a non-converged iterate fails chain-QR factorization.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from legged_estimation.inference.acados.stages import ITERATION_CAP, NOT_A_NUMBER, STATUS_NAMES, SUCCESS, StageSolver
from legged_estimation.inference.protocol import Solution
from legged_estimation.inference.reference_gn import newest_covariance
from legged_estimation.problems.bloesch.packing import stage_parameters, window_scale
from legged_estimation.problems.bloesch.window import BloeschWindow


@dataclass(frozen=True)
class AcadosBloeschOptions:
    """SQP residual tolerance and iteration cap for AcadosBloesch."""

    tolerance: float  # on each of acados's residuals, in scaled units
    max_steps: int  # SQP iterations

    def __post_init__(self) -> None:
        if not 1 <= self.max_steps <= ITERATION_CAP:
            raise ValueError(f"max_steps must be between 1 and the generated code's {ITERATION_CAP}, got "
                             f"{self.max_steps}")


def _with_a_covariance(start: BloeschWindow, kept: list[np.ndarray]) -> BloeschWindow:
    """
    Retracts start by kept if the resulting window admits a valid terminal covariance, otherwise returns start.
    Args:
        - start: warm-start BloeschWindow
        - kept: per-node unscaled tangent increments, each of shape (15 + 3m,)
    Returns:
        - window: retracted BloeschWindow if factorizable, else start
    """
    try:
        window = start.retract(kept)
        newest_covariance(window)
    except (np.linalg.LinAlgError, ValueError):
        return start
    return window


class AcadosBloesch:
    """Bloesch WindowSolver backend caching one acados StageSolver per (m, n, tolerance, max_steps) tuple."""

    def __init__(self) -> None:
        self.solvers: dict[tuple, StageSolver] = {}

    def _solver(self, m: int, n: int, options: AcadosBloeschOptions) -> StageSolver:
        key = (m, n, options.tolerance, options.max_steps)
        if key not in self.solvers:
            self.solvers[key] = StageSolver("bloesch", m, n)
            self.solvers[key].options(options.max_steps, options.tolerance)
        return self.solvers[key]

    def solve(self, problem: BloeschWindow, options: AcadosBloeschOptions) -> Solution:
        """
        Solves a BloeschWindow via curvature-scaled acados Gauss-Newton SQP.
        Args:
            - problem: warm-started BloeschWindow
            - options: acados SQP residual tolerance and iteration limit
        Returns:
            - solution: Solution with retracted BloeschWindow and SQP diagnostics (newest_covariance deferred)
        Raises:
            - ValueError: if the window exceeds the generated stage horizon
        """
        t0 = time.perf_counter()
        n = len(problem.nodes)
        s = window_scale(problem)  # (15 + 3m,)
        P, pg = stage_parameters(problem, s)
        solver = self._solver(problem.nodes[0].m, n, options)
        status = solver.solve(P, pg)
        if not np.all(np.isfinite(solver.x)):  # an iterate that is not finite keeps the start
            return Solution(problem, STATUS_NAMES[NOT_A_NUMBER], False, solver.iterations(), None, None, "final",
                            time.perf_counter() - t0)
        increments = list(solver.x.reshape(n, -1) * s)  # n arrays of shape (15 + 3m,)
        solved = problem.retract(increments) if status == SUCCESS else _with_a_covariance(problem, increments)
        return Solution(solved, STATUS_NAMES.get(status, str(status)), status == SUCCESS, solver.iterations(), None,
                        None, "final", time.perf_counter() - t0)
