r"""
Right-invariant kinematic measurement model of Hartley's estimator for active stance contacts in use order:

    z_i = R_WB y_i - (p_{c_i} - p)
    H_i = [0, 0, -I, ..., I, ..., 0]
    \bar N = (I \otimes R_WB) R_y (I \otimes R_WB)^\top

With invariant error \xi = -\delta, z = -H \xi to first order and the group update is Exp(K z) \hat X. In relative
coordinates \zeta_{c_i} = \xi_{c_i} - \xi_p, H D^{-1} reduces to I on \zeta_{c_i}.
"""

from __future__ import annotations

import numpy as np

from legged_estimation.models.hartley.state import P_, State, dim, foot


def innovation(x: State, y: np.ndarray, legs: list[int]) -> np.ndarray:
    r"""
    Evaluates stacked world-frame kinematic innovations z_i = R_WB y_i - (p_{c_i} - p) for the measured stance legs.
    Args:
        - x: prior state containing all measured legs
        - y: body-frame contact positions of all M robot contacts in m, shape (M, 3)
        - legs: measured robot contact indices in use order (length k)
    Returns:
        - z: stacked world-frame kinematic innovations in m, shape (3 * k,)
    """
    R = x.R_WB
    return np.concatenate([R @ y[i] - (x.feet[x.column(i)] - x.p) for i in legs]) if legs else np.zeros(0)


def measurement_jacobian(m: int, columns: list[int]) -> np.ndarray:
    r"""
    Builds the stacked constant world-frame measurement Jacobian H with -I on \xi_p and I on \xi_{c_j}.
    Args:
        - m: number of active contacts in the state
        - columns: measured state contact column indices in use order (length k)
    Returns:
        - H: stacked constant measurement Jacobian, shape (3 * k, 15 + 3 * m)
    """
    H = np.zeros((3 * len(columns), dim(m)))
    for r, j in enumerate(columns):
        H[3 * r : 3 * r + 3, P_] = -np.eye(3)
        H[3 * r : 3 * r + 3, foot(j)] = np.eye(3)
    return H


def relative_jacobian(m: int, columns: list[int]) -> np.ndarray:
    r"""
    Builds the relative-coordinate measurement Jacobian H D^{-1} with I on \zeta_{c_j} and zero elsewhere.
    Args:
        - m: number of active contacts in the state
        - columns: measured state contact column indices in use order (length k)
    Returns:
        - H_rel: relative-coordinate measurement Jacobian, shape (3 * k, 15 + 3 * m)
    """
    H = np.zeros((3 * len(columns), dim(m)))
    for r, j in enumerate(columns):
        H[3 * r : 3 * r + 3, foot(j)] = np.eye(3)
    return H


def world_noise(R_WB: np.ndarray, R_y: np.ndarray) -> np.ndarray:
    r"""
    Rotates the stacked body-frame kinematic covariance into W blockwise as \bar N = (I \otimes R_WB) R_y
    (I \otimes R_WB)^\top.
    Args:
        - R_WB: prior attitude matrix, shape (3, 3)
        - R_y: stacked body-frame measurement covariance in m^2, shape (3 * k, 3 * k)
    Returns:
        - N_bar: stacked world-frame measurement covariance in m^2, shape (3 * k, 3 * k)
    """
    k = R_y.shape[0] // 3
    N = np.zeros_like(R_y)
    for r in range(k):
        for s in range(k):
            block = R_y[3 * r : 3 * r + 3, 3 * s : 3 * s + 3]
            if r == s or block.any():
                N[3 * r : 3 * r + 3, 3 * s : 3 * s + 3] = R_WB @ block @ R_WB.T
    return N
