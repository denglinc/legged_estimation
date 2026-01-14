r"""
Rotation-vector maps on SO(3) and integrated rotation matrices in NumPy:

    Exp(\phi) = I + (\sin\theta/\theta) [\phi]_\times + ((1-\cos\theta)/\theta^2) [\phi]_\times^2      \theta = |\phi|
    Exp(\phi + \epsilon) \approx Exp(\phi) Exp(J_r(\phi) \epsilon) \approx Exp(J_l(\phi) \epsilon) Exp(\phi)
    J_l(\phi) = J_r(-\phi) = J_r(\phi)^\top
    \Gamma_n(\omega, dt) = \sum_{m \ge 0} dt^{m+n} / (m+n)! [\omega]_\times^m
    \Gamma_0 = Exp(\omega dt),  \Gamma_1 = dt J_l(\omega dt)

Closed forms switch to Taylor series near zero angle: below \theta = 1e-4 for Exp, Log, and Jacobians, and below
\theta = 0.1 (10 terms) for \Gamma_n. Log uses atan2 and raises within 1e-6 of \pi.
"""

from __future__ import annotations

import math

import numpy as np

SMALL_ANGLE = 1e-4
GAMMA_SERIES_ANGLE = 0.1
GAMMA_SERIES_TERMS = 10
LOG_PI_MARGIN = 1e-6
_I3 = np.eye(3)
_I3.flags.writeable = False


def skew(w: np.ndarray) -> np.ndarray:
    r"""
    Maps a 3-vector to its skew-symmetric cross-product matrix [w]_\times.
    Args:
        - w: vector, shape (3,)
    Returns:
        - S: skew-symmetric matrix [w]_\times, shape (3, 3)
    """
    a, b, c = np.asarray(w).tolist()
    return np.array([[0.0, -c, b], [c, 0.0, -a], [-b, a, 0.0]])


def vee(S: np.ndarray) -> np.ndarray:
    r"""
    Extracts w such that [w]_\times = 1/2 (S - S^\top).
    Args:
        - S: square matrix, shape (3, 3)
    Returns:
        - w: axial vector of the skew-symmetric part, shape (3,)
    """
    return 0.5 * np.array([S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1]])


def _one_minus_cos_over_th2(th: float) -> float:
    # Half-angle form 0.5 * sinc(th / 2)^2 avoids small-angle cancellation in 1 - cos(th).
    s = math.sin(0.5 * th) / (0.5 * th)
    return 0.5 * s * s


def exp(phi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the SO(3) exponential map R = Exp(\phi).
    Args:
        - phi: rotation vector in rad, shape (3,)
    Returns:
        - R: rotation matrix, shape (3, 3)
    """
    th2 = float(phi @ phi)
    K = skew(phi)
    if th2 < SMALL_ANGLE**2:
        a, b = 1.0 - th2 / 6.0, 0.5 - th2 / 24.0
    else:
        th = math.sqrt(th2)
        a, b = math.sin(th) / th, _one_minus_cos_over_th2(th)
    return _I3 + a * K + b * (K @ K)


def log(R: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the principal SO(3) logarithm \phi = Log(R).
    Note: Uses atan2 on the skew part and trace; raises ValueError when the rotation angle is within 1e-6 rad of \pi.
    Args:
        - R: rotation matrix, shape (3, 3)
    Returns:
        - phi: principal rotation vector in rad, shape (3,)
    """
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = math.sqrt(v @ v)
    c = 0.5 * (float(np.trace(R)) - 1.0)
    th = math.atan2(s, c)
    if th > math.pi - LOG_PI_MARGIN:
        raise ValueError(f"Log of a rotation within {LOG_PI_MARGIN} rad of pi is not supported (angle {th})")
    if s < SMALL_ANGLE and c > 0.0:
        # theta / sin(theta) = 1 + theta^2 / 6 + ..., with theta^2 ~ s^2 to this order (c > 0: not near pi)
        return (1.0 + s * s / 6.0) * v
    return (th / s) * v


def jr(phi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the SO(3) right Jacobian J_r(\phi) = I - ((1-\cos\theta)/\theta^2) [\phi]_\times +
    ((\theta-\sin\theta)/\theta^3) [\phi]_\times^2.
    Args:
        - phi: rotation vector in rad, shape (3,)
    Returns:
        - J_r: right Jacobian matrix, shape (3, 3)
    """
    th2 = float(phi @ phi)
    K = skew(phi)
    if th2 < SMALL_ANGLE**2:
        a, b = 0.5 - th2 / 24.0, 1.0 / 6.0 - th2 / 120.0
    else:
        th = math.sqrt(th2)
        a, b = _one_minus_cos_over_th2(th), (th - math.sin(th)) / (th2 * th)
    return _I3 - a * K + b * (K @ K)


def jr_inv(phi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the inverse right Jacobian J_r(\phi)^{-1} = I + 1/2 [\phi]_\times +
    (1/\theta^2 - (1+\cos\theta)/(2\theta\sin\theta)) [\phi]_\times^2.
    Note: Only defined for |\phi| < \pi - 1e-6.
    Args:
        - phi: rotation vector in rad, shape (3,)
    Returns:
        - J_r_inv: inverse right Jacobian matrix, shape (3, 3)
    """
    th2 = float(phi @ phi)
    K = skew(phi)
    if th2 < SMALL_ANGLE**2:
        c = 1.0 / 12.0 + th2 / 720.0
    else:
        th = math.sqrt(th2)
        sin_th = math.sin(th)
        if th >= math.pi - LOG_PI_MARGIN or abs(sin_th) < 1e-12:
            raise ValueError(f"J_r^-1 of a rotation within {LOG_PI_MARGIN} rad of pi is not supported (angle {th})")
        c = 1.0 / th2 - (1.0 + math.cos(th)) / (2.0 * th * sin_th)
    return _I3 + 0.5 * K + c * (K @ K)


def jl(phi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the SO(3) left Jacobian J_l(\phi) = J_r(-\phi).
    Args:
        - phi: rotation vector in rad, shape (3,)
    Returns:
        - J_l: left Jacobian matrix, shape (3, 3)
    """
    return jr(-phi)


def jl_inv(phi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the inverse SO(3) left Jacobian J_l(\phi)^{-1} = J_r(-\phi)^{-1}.
    Note: Only defined for |\phi| < \pi - 1e-6.
    Args:
        - phi: rotation vector in rad, shape (3,)
    Returns:
        - J_l_inv: inverse left Jacobian matrix, shape (3, 3)
    """
    return jr_inv(-phi)


def project(R: np.ndarray) -> np.ndarray:
    r"""
    Projects a matrix onto SO(3) via SVD as U diag(1, 1, det(U V^\top)) V^\top.
    Args:
        - R: near-rotation matrix, shape (3, 3)
    Returns:
        - R_proj: nearest rotation matrix, shape (3, 3)
    """
    U, _, Vt = np.linalg.svd(R)
    return U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt


def gamma(n: int, w: np.ndarray, dt: float) -> np.ndarray:
    r"""
    Evaluates the integrated rotation matrix \Gamma_n(\omega, dt) = \sum_{m \ge 0} dt^{m+n} / (m+n)! [\omega]_\times^m.
    Note: \omega is an angular rate in rad/s, not a rotation increment; defined here for n in {0, 1, 2, 3}.
    Args:
        - n: integration order in {0, 1, 2, 3}
        - w: angular rate in rad/s, shape (3,)
        - dt: interval duration in s
    Returns:
        - Gamma_n: integrated rotation matrix, shape (3, 3)
    """
    if n not in (0, 1, 2, 3):
        raise ValueError(f"Gamma is defined here for n = 0..3, got {n}")
    phi = w * dt
    th = float(np.linalg.norm(phi))
    K = skew(phi)
    if th < GAMMA_SERIES_ANGLE:
        # dt^n * sum_m K^m / (m + n)!, ten terms: exact to rounding below 0.1 rad
        S, Km = np.zeros((3, 3)), np.eye(3)
        for m in range(GAMMA_SERIES_TERMS):
            S += Km / math.factorial(m + n)
            Km = Km @ K
        return dt**n * S
    U = K / th
    U2 = U @ U
    I3 = np.eye(3)
    s, c = math.sin(th), math.cos(th)
    if n == 0:
        return I3 + s * U + (1 - c) * U2
    if n == 1:
        return dt * (I3 + (1 - c) / th * U + (th - s) / th * U2)
    if n == 2:
        return dt**2 * (0.5 * I3 + (th - s) / th**2 * U + (0.5 * th**2 + c - 1) / th**2 * U2)
    return dt**3 * (I3 / 6 + (0.5 * th**2 + c - 1) / th**3 * U + (th**3 / 6 - th + s) / th**3 * U2)
