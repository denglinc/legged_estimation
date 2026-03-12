r"""
Outer first-estimate Gauss-Newton iteration for Hartley's window backed by stagewise QP subproblem solvers.
Translates the window to its oldest base, applies curvature scaling from problems.hartley.slots, solves one linearized
QP per iteration (Fatrop or acados), and delegates stopping and failure policy decisions to inference.policies.iterate.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from legged_estimation.inference.policies import Converged, Fixed, P3, iterate
from legged_estimation.inference.protocol import Solution
from legged_estimation.problems.hartley.slots import SlotStages, moved_back, slot_index, slot_stages, stage_states
from legged_estimation.problems.hartley.window import HartleyWindow

# (slots, states, stage parameters (n, np), the arrival's (npg,)) -> the scaled increments, shape (n, d)
QpSolver = Callable[[int, int, np.ndarray, np.ndarray], np.ndarray]


class QpStep:
    """Single linearized QP step adapter exposing step() and step_norm() to inference.policies.iterate."""

    def __init__(self, blocks: list, increments: list[np.ndarray]) -> None:
        self.blocks, self.increments = blocks, increments

    def step(self) -> list[np.ndarray]:
        """
        Validates finiteness and returns the unscaled per-node tangent increments.
        Returns:
            - increments: per-node tangent increments, each of shape (d_j,)
        Raises:
            - ValueError: if any node increment contains non-finite values
        """
        if not all(np.all(np.isfinite(d)) for d in self.increments):
            raise ValueError("the QP's step is not finite")
        return self.increments

    def step_norm(self) -> float:
        r"""
        Evaluates the whitened Gauss-Newton step norm ||A \delta||_2 from the window's factor linearization.
        Returns:
            - norm: Euclidean norm ||A \delta||_2
        """
        total = 0.0
        for b in self.blocks:
            r = sum(J @ self.increments[node] for node, J in zip(b.nodes, b.J, strict=True))
            total += float(r @ r)
        return float(np.sqrt(total))


def qp_step(stages: SlotStages, window: HartleyWindow, qp: QpSolver) -> QpStep:
    """
    Linearizes a HartleyWindow at its current iterates and solves one scaled stagewise QP subproblem.
    Args:
        - stages: initial slot packing, curvature scale, and translation metadata
        - window: current HartleyWindow in the oldest-base frame
        - qp: stagewise QP backend returning scaled increments of shape (n, d)
    Returns:
        - step_obj: QpStep holding factor blocks and unscaled per-node increments
    Raises:
        - np.linalg.LinAlgError: if the QP subproblem solve fails
    """
    blocks = window.linearize()
    z = qp(stages.slots, len(window.nodes), *stage_states(stages, window, blocks))  # (n, d)
    delta = z * stages.scale  # (n, d)
    return QpStep(blocks, [delta[k][slot_index(x, stages.slots)] for k, x in enumerate(window.nodes)])


def solve_hartley(problem: HartleyWindow, policy: Converged | P3 | Fixed, qp: QpSolver) -> Solution:
    """
    Solves a HartleyWindow to its first-estimate fixed point via outer Gauss-Newton QP iterations.
    Args:
        - problem: warm-started HartleyWindow
        - policy: outer-loop stopping policy (Converged, P3, or Fixed)
        - qp: stagewise QP backend callable
    Returns:
        - solution: Solution translated back to the input working frame (newest_covariance left as None)
    """
    t0 = time.perf_counter()
    stages = slot_stages(problem)
    out = iterate(stages.window, policy, lambda window: qp_step(stages, window, qp))
    return Solution(moved_back(problem, out.problem, stages.translation), out.status, out.success,
                    len(out.step_norms), out.step_norms, None, "final", time.perf_counter() - t0)
