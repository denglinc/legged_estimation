r"""
Symbolic SE_{2+m}(3) maps in CasADi, representing an element as rotation R and a list of k translation columns:

    Exp(\xi) = (Exp(\phi), J_l(\phi) \rho_i),  Log(X) = (\phi, J_l^{-1}(\phi) t_i)
    X^{-1} = (R^\top, -R^\top t_i),  X_1 X_2 = (R_1 R_2, R_1 t'_i + t_i)
    J_l^{-1}(\xi): diagonal J_l^{-1}(\phi), first block column -J_l^{-1}(\phi) C(\phi, \rho_i) J_l^{-1}(\phi)

C(\phi, \rho) uses c_1 = g_3, c_2 = g_4, and c_3 from series.py (18-term series below 2 rad).
"""

from __future__ import annotations

import casadi as ca

from legged_estimation.lie.symbolic import so3
from legged_estimation.lie.symbolic.series import c3, g


def _columns(xi: ca.SX) -> int:
    if xi.shape[0] < 3 or xi.shape[0] % 3:
        raise ValueError(f"a tangent vector of SE_k(3) has 3 + 3k entries, got {xi.shape[0]}")
    return xi.shape[0] // 3 - 1


def c_block(phi: ca.SX, rho: ca.SX) -> ca.SX:
    r"""
    Evaluates the symbolic off-diagonal SE(3) left-Jacobian block C(\phi, \rho).
    Args:
        - phi: rotation vector in rad, shape (3,)
        - rho: translation tangent column, shape (3,)
    Returns:
        - C: off-diagonal Jacobian block C(\phi, \rho), shape (3, 3)
    """
    th2 = ca.dot(phi, phi)
    P, Pr = so3.skew(phi), so3.skew(rho)
    PPr, PrP = ca.mtimes(P, Pr), ca.mtimes(Pr, P)
    PPrP = ca.mtimes(PPr, P)
    return (0.5 * Pr + g(3, th2) * (PPr + PrP + PPrP) + g(4, th2) * (ca.mtimes(P, PPr) + ca.mtimes(PrP, P) - 3 * PPrP)
            + c3(th2) * (ca.mtimes(PPrP, P) + ca.mtimes(P, PPrP)))


def exp(xi: ca.SX) -> tuple[ca.SX, list[ca.SX]]:
    r"""
    Evaluates the symbolic SE_k(3) exponential map Exp(\xi) = (Exp(\phi), J_l(\phi) \rho_i).
    Args:
        - xi: tangent vector (\phi, \rho_1, ..., \rho_k), shape (3 + 3 * k,)
    Returns:
        - R: rotation matrix, shape (3, 3)
        - cols: list of k translation columns, each shape (3,)
    """
    k = _columns(xi)
    phi = xi[0:3]
    J = so3.jl(phi)
    return so3.exp(phi), [ca.mtimes(J, xi[3 + 3 * i : 6 + 3 * i]) for i in range(k)]


def log(R: ca.SX, cols: list) -> ca.SX:
    r"""
    Evaluates the symbolic SE_k(3) logarithm Log(X) = (\phi, J_l^{-1}(\phi) t_i).
    Args:
        - R: rotation of X, shape (3, 3)
        - cols: list of k translation columns, each shape (3,)
    Returns:
        - xi: tangent vector (\phi, \rho_1, ..., \rho_k), shape (3 + 3 * k,)
    """
    phi = so3.log(R)
    Ji = so3.jl_inv(phi)
    return ca.vertcat(phi, *[ca.mtimes(Ji, t) for t in cols])


def inverse(R: ca.SX, cols: list) -> tuple[ca.SX, list[ca.SX]]:
    r"""
    Evaluates the symbolic SE_k(3) group inverse X^{-1} = (R^\top, -R^\top t_i).
    Args:
        - R: rotation of X, shape (3, 3)
        - cols: list of k translation columns, each shape (3,)
    Returns:
        - R_inv: inverse rotation matrix, shape (3, 3)
        - cols_inv: list of k inverse translation columns, each shape (3,)
    """
    return R.T, [-ca.mtimes(R.T, t) for t in cols]


def compose(R1: ca.SX, cols1: list, R2: ca.SX, cols2: list) -> tuple[ca.SX, list[ca.SX]]:
    r"""
    Evaluates the symbolic SE_k(3) group product X_1 X_2 = (R_1 R_2, R_1 t_{2,i} + t_{1,i}).
    Args:
        - R1: rotation of X_1, shape (3, 3)
        - cols1: list of k translation columns of X_1, each shape (3,)
        - R2: rotation of X_2, shape (3, 3)
        - cols2: list of k translation columns of X_2, each shape (3,)
    Returns:
        - R: composed rotation matrix, shape (3, 3)
        - cols: list of k composed translation columns, each shape (3,)
    """
    return ca.mtimes(R1, R2), [ca.mtimes(R1, t2) + t1 for t1, t2 in zip(cols1, cols2, strict=True)]


def jl_inv(xi: ca.SX) -> ca.SX:
    r"""
    Evaluates the symbolic inverse SE_k(3) left Jacobian J_l^{-1}(\xi).
    Args:
        - xi: tangent vector (\phi, \rho_1, ..., \rho_k), shape (3 + 3 * k,)
    Returns:
        - J_l_inv: inverse left Jacobian matrix, shape (3 + 3 * k, 3 + 3 * k)
    """
    k = _columns(xi)
    phi = xi[0:3]
    Ji = so3.jl_inv(phi)
    J = ca.SX.zeros(3 + 3 * k, 3 + 3 * k)
    J[0:3, 0:3] = Ji
    for i in range(k):
        rows = slice(3 + 3 * i, 6 + 3 * i)
        J[rows, rows] = Ji
        J[rows, 0:3] = -ca.mtimes(Ji, ca.mtimes(c_block(phi, xi[rows]), Ji))
    return J
