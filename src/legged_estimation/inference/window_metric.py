r"""
Mahalanobis window distance \varepsilon = ||R^* (X \boxminus X^*)||_2 in posterior standard deviations relative to
chained QR factor R^* at SO(3)-normalized reference solution X^*.
"""

from __future__ import annotations

from legged_estimation.inference.reference_gn import factorize
from legged_estimation.problems.elimination import ChainFactors
from legged_estimation.problems.protocol import WindowProblem


def reference_metric(reference: WindowProblem) -> ChainFactors:
    """
    Computes the block-bidiagonal chain QR factorization at a reference WindowProblem solution.
    Args:
        - reference: SO(3)-normalized WindowProblem at its reference solution
    Returns:
        - factors: ChainFactors defining the posterior precision metric R^*
    """
    return factorize(reference)


def distance(problem: WindowProblem, reference: WindowProblem, factors: ChainFactors) -> float:
    r"""
    Evaluates ||R^* (X \boxminus X^*)||_2 between SO(3)-projected solver output X and reference solution X^*.
    Args:
        - problem: WindowProblem at solver output states
        - reference: WindowProblem at reference solution states
        - factors: ChainFactors from reference_metric(reference)
    Returns:
        - eps: Mahalanobis distance in posterior standard deviations
    """
    return factors.metric(problem.normalized().boxminus(reference.normalized()))
