r"""
Kinematic measurement model of Bloesch's estimator: body-frame contact positions relative to the base for the contacts
used at a step, paired with the stacked covariance R_y of models/sensors.py:

    h_i(x) = R_WB^\top (p_{c_i} - p)
    \partial h_i / \partial \delta:  -R_WB^\top on p,  [h_i(x)]_\times on \theta,  R_WB^\top on p_{c_i}
"""

from __future__ import annotations

import numpy as np

from legged_estimation.lie import so3
from legged_estimation.models.bloesch.state import P_, TH_, State, dim, foot


def h(x: State) -> np.ndarray:
    r"""
    Predicts body-frame contact positions h_i(x) = R_WB^\top (p_{c_i} - p) for all m contacts.
    Args:
        - x: state with m contacts
    Returns:
        - y_pred: predicted contact positions relative to base in B, in m, shape (m, 3)
    """
    return (x.feet - x.p) @ x.R_WB  # (m, 3)


def H_matrix(x: State, contacts: np.ndarray | None = None) -> np.ndarray:
    r"""
    Evaluates the stacked kinematic measurement Jacobian \partial h / \partial \delta at state x.
    Args:
        - x: linearization state with m contacts
        - contacts: measured contact indices in use order, shape (k,), or None for all m contacts
    Returns:
        - H: stacked kinematic Jacobian, shape (3 * k, 15 + 3 * m)
    """
    used = range(x.m) if contacts is None else [int(i) for i in contacts]
    H = np.zeros((3 * len(used), dim(x.m)))
    R_BW = x.R_WB.T
    r_b = h(x)
    for r, i in enumerate(used):
        rows = slice(3 * r, 3 * r + 3)
        H[rows, P_] = -R_BW
        H[rows, TH_] = so3.skew(r_b[i])
        H[rows, foot(i)] = R_BW
    return H
