r"""
Entire functions of \theta^2 behind SO(3) and SE_k(3) maps as CasADi expressions exact at zero angle:

    g_q(\theta^2) = \sum_{l \ge 0} (-\theta^2)^l / (2l + q)!
    g_1 = \sin\theta/\theta,  g_2 = (1-\cos\theta)/\theta^2
    g_3 = (\theta-\sin\theta)/\theta^3,  g_4 = (\theta^2/2+\cos\theta-1)/\theta^4
    \beta(\theta^2) = \sum_{k \ge 1} |B_{2k}| / (2k)! \theta^{2k-2} = 1/\theta^2 - (1+\cos\theta)/(2\theta\sin\theta)
    c_3(\theta^2) = \sum_j (-1)^j (j+1) \theta^{2j} / (2j+5)! = (2\theta - 3\sin\theta + \theta\cos\theta)/(2\theta^5)

Each coefficient uses an 18-term Horner series below \theta = 2 rad and its closed form above, with a safe dummy angle
in the unselected closed-form branch.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction

import casadi as ca

SWITCH = 2.0
TERMS = 18


def _bernoulli(n: int) -> list[Fraction]:
    B = [Fraction(1)]
    for m in range(1, n + 1):
        B.append(-sum(math.comb(m + 1, k) * B[k] for k in range(m)) / (m + 1))
    return B


_BERN = _bernoulli(2 * TERMS + 2)
_G = {q: [(-1) ** j / math.factorial(2 * j + q) for j in range(TERMS)] for q in (1, 2, 3, 4)}
_BETA = [float(abs(_BERN[2 * k]) / math.factorial(2 * k)) for k in range(1, TERMS + 1)]
_C3 = [(-1) ** j * (j + 1) / math.factorial(2 * j + 5) for j in range(TERMS)]


def _horner(coeffs: list[float], t: ca.SX) -> ca.SX:
    out = coeffs[-1]
    for c in reversed(coeffs[:-1]):
        out = out * t + c
    return out


def _coefficient(th2: ca.SX, series: list[float], closed: Callable[[ca.SX], ca.SX]) -> ca.SX:
    small = th2 < SWITCH**2
    th = ca.sqrt(ca.if_else(small, 1.0, th2))
    return ca.if_else(small, _horner(series, th2), closed(th))


def g(q: int, th2: ca.SX) -> ca.SX:
    r"""
    Evaluates g_q(\theta^2) = \sum_{l \ge 0} (-\theta^2)^l / (2l + q)! for q in {1, 2, 3, 4}.
    Args:
        - q: series index in {1, 2, 3, 4}
        - th2: squared rotation angle \theta^2, shape ()
    Returns:
        - g_q: scalar series/closed-form expression, shape ()
    """
    closed = {
        1: lambda th: ca.sin(th) / th,
        2: lambda th: 0.5 * (ca.sin(0.5 * th) / (0.5 * th)) ** 2,
        3: lambda th: (th - ca.sin(th)) / th**3,
        4: lambda th: (0.5 * th**2 - 2 * ca.sin(0.5 * th) ** 2) / th**4,
    }[q]
    return _coefficient(th2, _G[q], closed)


def beta(th2: ca.SX) -> ca.SX:
    r"""
    Evaluates \beta(\theta^2) = 1/\theta^2 - (1+\cos\theta)/(2\theta\sin\theta), the [\phi]_\times^2 coefficient of
    J_l^{-1} for |\phi| < \pi.
    Args:
        - th2: squared rotation angle \theta^2, shape ()
    Returns:
        - beta_val: scalar J_l^{-1} quadratic coefficient, shape ()
    """
    return _coefficient(th2, _BETA, lambda th: 1 / th**2 - (1 + ca.cos(th)) / (2 * th * ca.sin(th)))


def c3(th2: ca.SX) -> ca.SX:
    r"""
    Evaluates c_3(\theta^2) = (2\theta - 3\sin\theta + \theta\cos\theta) / (2\theta^5).
    Args:
        - th2: squared rotation angle \theta^2, shape ()
    Returns:
        - c3_val: scalar SE_k(3) left-Jacobian coefficient c_3, shape ()
    """
    return _coefficient(th2, _C3, lambda th: (2 * th - 3 * ca.sin(th) + th * ca.cos(th)) / (2 * th**5))
