r"""
Symbolic SO(3) maps in CasADi with values, Jacobians, and Hessians finite and exact at zero angle:

    Exp(\phi) = I + a(\theta^2) [\phi]_\times + b(\theta^2) [\phi]_\times^2
    Log(R) = (\theta/\sin\theta) v,  v = vee(R),  \sin\theta = |v|
    J_l(\phi) = I + g_2 [\phi]_\times + g_3 [\phi]_\times^2
    J_l^{-1}(\phi) = I - 1/2 [\phi]_\times + \beta [\phi]_\times^2
    \Gamma_n(\omega, dt) = dt^n (I/n! + g_{n+1} K + g_{n+2} K^2),  K = [\omega dt]_\times,  n in {0, 1, 2}

Exp and Log switch to sixth-order series below 1e-3 rad with a safe dummy argument in the closed-form branch. Below
\pi - 1e-3, symbolic and NumPy SO(3) maps agree to machine precision across both branch switches.
"""

from __future__ import annotations

import math

import casadi as ca

from legged_estimation.lie.symbolic.series import beta, g

SWITCH = 1e-3


def skew(w: ca.SX | ca.MX) -> ca.SX:
    r"""
    Maps a symbolic 3-vector to its skew-symmetric matrix [w]_\times.
    Args:
        - w: vector, shape (3,)
    Returns:
        - S: skew-symmetric matrix [w]_\times, shape (3, 3)
    """
    return ca.vertcat(
        ca.horzcat(0, -w[2], w[1]),
        ca.horzcat(w[2], 0, -w[0]),
        ca.horzcat(-w[1], w[0], 0),
    )


def vee(S: ca.SX) -> ca.SX:
    r"""
    Extracts w such that [w]_\times = 1/2 (S - S^\top).
    Args:
        - S: symbolic square matrix, shape (3, 3)
    Returns:
        - w: axial vector of the skew-symmetric part, shape (3,)
    """
    return 0.5 * ca.vertcat(S[2, 1] - S[1, 2], S[0, 2] - S[2, 0], S[1, 0] - S[0, 1])


def exp(phi: ca.SX) -> ca.SX:
    r"""
    Evaluates the symbolic SO(3) exponential map R = Exp(\phi).
    Args:
        - phi: rotation vector in rad, shape (3,)
    Returns:
        - R: rotation matrix, shape (3, 3)
    """
    th2 = ca.dot(phi, phi)
    small = th2 < SWITCH**2
    th = ca.sqrt(ca.if_else(small, 1.0, th2))  # a safe dummy angle inside the series branch
    half = 0.5 * th
    sinc_half = ca.sin(half) / half
    a = ca.if_else(small, 1 - th2 / 6 + th2**2 / 120 - th2**3 / 5040, ca.sin(th) / th)
    # (1 - cos th) / th^2 in the half-angle form, exact where the series is not used
    b = ca.if_else(small, 0.5 - th2 / 24 + th2**2 / 720 - th2**3 / 40320, 0.5 * sinc_half**2)
    K = skew(phi)
    return ca.SX.eye(3) + a * K + b * ca.mtimes(K, K)


def log(R: ca.SX) -> ca.SX:
    r"""
    Evaluates the principal symbolic SO(3) logarithm \phi = Log(R).
    Note: Agrees with NumPy log(R) for rotation angles below \pi - 1e-3.
    Args:
        - R: rotation matrix, shape (3, 3)
    Returns:
        - phi: principal rotation vector in rad, shape (3,)
    """
    v = vee(R)
    s2 = ca.dot(v, v)
    small = s2 < SWITCH**2
    s = ca.sqrt(ca.if_else(small, 1.0, s2))  # safe dummy inside the series branch
    c = 0.5 * (ca.trace(R) - 1)
    # arcsin(s) / s = 1 + s^2/6 + 3 s^4/40 + 5 s^6/112 + ... (theta below pi/2 near the switch)
    ratio = ca.if_else(small, 1 + s2 / 6 + 3 * s2**2 / 40 + 5 * s2**3 / 112, ca.atan2(s, c) / s)
    return ratio * v


def jl(phi: ca.SX) -> ca.SX:
    r"""
    Evaluates the symbolic SO(3) left Jacobian J_l(\phi) = I + g_2 [\phi]_\times + g_3 [\phi]_\times^2.
    Args:
        - phi: rotation vector in rad, shape (3,)
    Returns:
        - J_l: left Jacobian matrix, shape (3, 3)
    """
    th2 = ca.dot(phi, phi)
    K = skew(phi)
    return ca.SX.eye(3) + g(2, th2) * K + g(3, th2) * ca.mtimes(K, K)


def jl_inv(phi: ca.SX) -> ca.SX:
    r"""
    Evaluates the symbolic inverse left Jacobian J_l^{-1}(\phi) = I - 1/2 [\phi]_\times + \beta [\phi]_\times^2.
    Args:
        - phi: rotation vector in rad, shape (3,)
    Returns:
        - J_l_inv: inverse left Jacobian matrix, shape (3, 3)
    """
    K = skew(phi)
    return ca.SX.eye(3) - 0.5 * K + beta(ca.dot(phi, phi)) * ca.mtimes(K, K)


def gamma(n: int, w: ca.SX, dt: ca.SX | float) -> ca.SX:
    r"""
    Evaluates the symbolic integrated rotation matrix \Gamma_n(\omega, dt) for n in {0, 1, 2}.
    Args:
        - n: integration order in {0, 1, 2}
        - w: angular rate in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
    Returns:
        - Gamma_n: integrated rotation matrix, shape (3, 3)
    """
    if n not in (0, 1, 2):
        raise ValueError(f"the CasADi Gamma is defined for n = 0, 1, 2, got {n}")
    phi = w * dt
    th2 = ca.dot(phi, phi)
    K = skew(phi)
    return dt**n * (ca.SX.eye(3) / math.factorial(n) + g(n + 1, th2) * K + g(n + 2, th2) * ca.mtimes(K, K))
