r"""
Cholesky covariance whitening W = L^{-1} for \Sigma = L L^\top so that |W e|^2 = e^\top \Sigma^{-1} e without forming
\Sigma^{-1}.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.linalg import solve_triangular


def whitener(Sigma: np.ndarray) -> np.ndarray:
    r"""
    Computes the lower-triangular whitener W = L^{-1} from the Cholesky factor \Sigma = L L^\top.
    Note: Raises np.linalg.LinAlgError if \Sigma is not positive definite.
    Args:
        - Sigma: symmetric positive-definite covariance matrix, shape (n, n)
    Returns:
        - W: lower-triangular whitening matrix, shape (n, n)
    """
    L = np.linalg.cholesky(Sigma)
    return solve_triangular(L, np.eye(len(Sigma)), lower=True)


def on_all_contacts(W: np.ndarray, legs: Sequence[int], m: int) -> np.ndarray:
    """
    Embeds a k-contact lower-triangular whitener into all m robot contacts (zero on unused contacts) and packs its
    lower triangle in np.tril_indices order.
    Args:
        - W: lower-triangular whitener for used contacts, shape (3 * k, 3 * k)
        - legs: ascending robot contact indices corresponding to the blocks of W
        - m: total number of robot contacts
    Returns:
        - w_tril: packed lower-triangular entries across all m contacts, shape (3 * m * (3 * m + 1) // 2,)
    Raises:
        - ValueError: if the embedded matrix has any non-zero entry above the diagonal
    """
    n = 3 * m
    out = np.zeros((n, n))
    rows = [3 * leg + r for leg in legs for r in range(3)]
    out[np.ix_(rows, rows)] = W
    if np.any(np.triu(out, 1) != 0.0):
        raise ValueError("a kinematic whitener is not lower triangular in the contacts' order")
    return out[np.tril_indices(n)]
