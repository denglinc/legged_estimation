r"""
Reference Markov-chain QR Gauss-Newton window solver serving as the numerical benchmark across Bloesch and Hartley
families, computing terminal marginal covariances [\Lambda^{-1}]_{kk} from a fresh sweep at the solved states.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from legged_estimation.inference.policies import BloeschGN, Converged, Fixed, P3, iterate
from legged_estimation.inference.protocol import Solution
from legged_estimation.problems.elimination import ChainFactors, chain_qr
from legged_estimation.problems.protocol import WindowProblem


def factorize(problem: WindowProblem) -> ChainFactors:
    """
    Linearizes a WindowProblem at its current states and computes its block-bidiagonal chain QR factorization.
    Args:
        - problem: WindowProblem at current node states
    Returns:
        - factors: ChainFactors of the linearized window
    """
    return chain_qr(problem.linearize(), problem.tangent_dims)


def newest_covariance(problem: WindowProblem) -> np.ndarray:
    r"""
    Evaluates the newest node's marginal covariance block [\Lambda^{-1}]_{kk} at the window's current states.
    Args:
        - problem: WindowProblem whose newest node has tangent dimension d_k
    Returns:
        - P_newest: marginal error covariance of the terminal node, shape (d_k, d_k)
    """
    return factorize(problem).newest_covariance()


@dataclass(frozen=True)
class ReferenceOptions:
    """Stopping policy configuration for ReferenceGN."""

    policy: Converged | BloeschGN | P3 | Fixed


class ReferenceGN:
    """Reference Python chain-QR Gauss-Newton WindowSolver backend."""

    def solve(self, problem: WindowProblem, options: ReferenceOptions) -> Solution:
        """
        Solves a WindowProblem via chain-QR Gauss-Newton steps under options.policy.
        Args:
            - problem: warm-started WindowProblem
            - options: stopping policy configuration
        Returns:
            - solution: Solution with solved WindowProblem and per-step norms (newest_covariance deferred)
        """
        t0 = time.perf_counter()
        out = iterate(problem, options.policy, factorize)
        return Solution(problem=out.problem, status=out.status, success=out.success, iterations=len(out.step_norms),
                        step_norms=out.step_norms, newest_covariance=None, factorized_at="final",
                        seconds=time.perf_counter() - t0)
