r"""
Kalman covariance prediction, Cholesky-verified innovation solve, and Joseph-form posterior covariance update shared
by BloeschEKF and HartleyInEKF.
"""

from __future__ import annotations

import numpy as np


def predict_covariance(P: np.ndarray, F: np.ndarray, Q: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the predicted prior covariance F P F^\top + Q.
    Args:
        - P: start-of-interval posterior covariance, shape (d, d)
        - F: discrete error-state transition matrix, shape (d, d)
        - Q: discrete interval process noise covariance, shape (d, d)
    Returns:
        - P_prior: predicted prior covariance, shape (d, d)
    """
    return F @ P @ F.T + Q


def gain(P: np.ndarray, H: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates the Kalman gain K = P H^\top S^{-1} and Cholesky-checked innovation covariance S = H P H^\top + R.
    Note: Raises ValueError if S contains non-finite entries or fails Cholesky factorization.
    Args:
        - P: prior covariance, shape (d, d)
        - H: measurement Jacobian, shape (m, d)
        - R: measurement noise covariance, shape (m, m)
    Returns:
        - K: Kalman gain, shape (d, m)
        - S: innovation covariance, shape (m, m)
    """
    S = H @ P @ H.T + R  # (m, m)
    if not np.all(np.isfinite(S)):
        raise ValueError("the innovation covariance holds a NaN or an infinity")
    try:
        np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        raise ValueError("the innovation covariance is not positive definite") from None
    return np.linalg.solve(S, H @ P).T, S


def joseph(P: np.ndarray, K: np.ndarray, H: np.ndarray, R: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the Joseph-form posterior covariance (I - K H) P (I - K H)^\top + K R K^\top.
    Args:
        - P: prior covariance, shape (d, d)
        - K: Kalman gain, shape (d, m)
        - H: measurement Jacobian, shape (m, d)
        - R: measurement noise covariance, shape (m, m)
    Returns:
        - P_post: symmetrized posterior covariance, shape (d, d)
    """
    I_KH = np.eye(P.shape[0]) - K @ H
    out = I_KH @ P @ I_KH.T + K @ R @ K.T
    return 0.5 * (out + out.T)
