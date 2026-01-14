r"""
Matrix Lie group SE_{2+m}(3) in NumPy: a rotation R paired with k = 2 + m translation-like columns (velocity, position,
and stance feet).

    X = (R, t_1, ..., t_k),  X^{-1} = (R^\top, -R^\top t_i),  X_1 X_2 = (R_1 R_2, R_1 t'_i + t_i)
    Exp(\xi) = (Exp(\phi), J_l(\phi) \rho_i),  Log(X) = (\phi, J_l^{-1}(\phi) t_i)
    Ad_X = [[R, 0], [[t_i]_\times R, R]]
    J_l(\xi) = [[J_l(\phi), 0], [C(\phi, \rho_i), J_l(\phi)]],  J_r(\xi) = J_l(-\xi)

An element is stored as (R, T) with T of shape (k, 3) holding t_i in row i. The off-diagonal block C(\phi, \rho) uses
an 18-term power series below 2 rad and closed forms above to avoid small-angle cancellation.
"""

from __future__ import annotations

import math

import numpy as np

from legged_estimation.lie import so3

C_SERIES_ANGLE = 2.0
C_SERIES_TERMS = 18

# c1 = sum_j (-1)^j th^2j / (2j+3)!, c2 = sum_j (-1)^j th^2j / (2j+4)!, c3 = sum_j (-1)^j (j+1) th^2j / (2j+5)!
_C1 = np.array([(-1) ** j / math.factorial(2 * j + 3) for j in range(C_SERIES_TERMS)])
_C2 = np.array([(-1) ** j / math.factorial(2 * j + 4) for j in range(C_SERIES_TERMS)])
_C3 = np.array([(-1) ** j * (j + 1) / math.factorial(2 * j + 5) for j in range(C_SERIES_TERMS)])
_POWERS = np.arange(C_SERIES_TERMS)


def c_coefficients(th: float) -> tuple[float, float, float]:
    r"""
    Evaluates the SE(3) left-Jacobian scalar coefficients c_1(\theta), c_2(\theta), and c_3(\theta).
    Args:
        - th: rotation angle |\phi| in rad
    Returns:
        - c1: (\theta - \sin\theta) / \theta^3
        - c2: (\theta^2 + 2\cos\theta - 2) / (2\theta^4)
        - c3: (2\theta - 3\sin\theta + \theta\cos\theta) / (2\theta^5)
    """
    if th < C_SERIES_ANGLE:
        powers = (th * th) ** _POWERS
        return float(_C1 @ powers), float(_C2 @ powers), float(_C3 @ powers)
    s, c = math.sin(th), math.cos(th)
    return ((th - s) / th**3, (th * th + 2 * c - 2) / (2 * th**4), (2 * th - 3 * s + th * c) / (2 * th**5))


def c_block(phi: np.ndarray, rho: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the off-diagonal SE(3) left-Jacobian block C(\phi, \rho) from [\phi]_\times and [\rho]_\times.
    Args:
        - phi: rotation vector in rad, shape (3,)
        - rho: translation tangent column, shape (3,)
    Returns:
        - C: off-diagonal left-Jacobian block C(\phi, \rho), shape (3, 3)
    """
    c1, c2, c3 = c_coefficients(float(np.linalg.norm(phi)))
    P, Pr = so3.skew(phi), so3.skew(rho)
    PPr, PrP = P @ Pr, Pr @ P
    PPrP = PPr @ P
    return (0.5 * Pr + c1 * (PPr + PrP + PPrP) + c2 * (P @ PPr + PrP @ P - 3 * PPrP)
            + c3 * (PPrP @ P + P @ PPrP))


def _columns(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xi = np.asarray(xi, dtype=float)
    return xi[:3], xi[3:].reshape(-1, 3)  # (3,), (k, 3)


def exp(xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates the SE_k(3) exponential map Exp(\xi) = (Exp(\phi), J_l(\phi) \rho_i).
    Args:
        - xi: tangent vector (\phi, \rho_1, ..., \rho_k), shape (3 + 3 * k,)
    Returns:
        - R: rotation matrix, shape (3, 3)
        - T: translation columns stacked as rows, shape (k, 3)
    """
    phi, rho = _columns(xi)
    return so3.exp(phi), rho @ so3.jl(phi).T  # (3, 3), (k, 3)


def log(R: np.ndarray, T: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the SE_k(3) logarithm Log(X) = (\phi, J_l^{-1}(\phi) t_i) with \phi = Log(R).
    Note: Only defined for rotation angle |\phi| < \pi - 1e-6.
    Args:
        - R: rotation matrix, shape (3, 3)
        - T: translation columns stacked as rows, shape (k, 3)
    Returns:
        - xi: tangent vector (\phi, \rho_1, ..., \rho_k), shape (3 + 3 * k,)
    """
    phi = so3.log(R)
    return np.concatenate([phi, (np.asarray(T, dtype=float) @ so3.jl_inv(phi).T).ravel()])  # (3 + 3 * k,)


def compose(R1: np.ndarray, T1: np.ndarray, R2: np.ndarray, T2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates the SE_k(3) group product X_1 X_2 = (R_1 R_2, R_1 t_{2,i} + t_{1,i}).
    Args:
        - R1: rotation of X_1, shape (3, 3)
        - T1: translation columns of X_1 as rows, shape (k, 3)
        - R2: rotation of X_2, shape (3, 3)
        - T2: translation columns of X_2 as rows, shape (k, 3)
    Returns:
        - R: composed rotation matrix, shape (3, 3)
        - T: composed translation columns as rows, shape (k, 3)
    """
    if np.shape(T1) != np.shape(T2):
        raise ValueError(f"SE_k(3) elements with different columns: {np.shape(T1)} and {np.shape(T2)}")
    return R1 @ R2, T2 @ R1.T + T1


def inverse(R: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates the SE_k(3) group inverse X^{-1} = (R^\top, -R^\top t_i).
    Args:
        - R: rotation of X, shape (3, 3)
        - T: translation columns of X as rows, shape (k, 3)
    Returns:
        - R_inv: inverse rotation matrix, shape (3, 3)
        - T_inv: inverse translation columns as rows, shape (k, 3)
    """
    return R.T, -T @ R


def adjoint(R: np.ndarray, T: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the SE_k(3) adjoint matrix Ad_X satisfying X Exp(\xi) X^{-1} = Exp(Ad_X \xi).
    Args:
        - R: rotation of X, shape (3, 3)
        - T: translation columns of X as rows, shape (k, 3)
    Returns:
        - Ad: adjoint matrix Ad_X, shape (3 + 3 * k, 3 + 3 * k)
    """
    k = len(T)
    Ad = np.zeros((3 + 3 * k, 3 + 3 * k))
    Ad[:3, :3] = R
    for i in range(k):
        rows = slice(3 + 3 * i, 6 + 3 * i)
        Ad[rows, :3] = so3.skew(T[i]) @ R
        Ad[rows, rows] = R
    return Ad


def jl(xi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the SE_k(3) left Jacobian J_l(\xi) satisfying Exp(\xi + \epsilon) \approx Exp(J_l(\xi) \epsilon) Exp(\xi).
    Args:
        - xi: tangent vector, shape (3 + 3 * k,)
    Returns:
        - J_l: block lower-triangular left Jacobian, shape (3 + 3 * k, 3 + 3 * k)
    """
    phi, rho = _columns(xi)
    J = np.kron(np.eye(1 + len(rho)), so3.jl(phi))
    for i, r in enumerate(rho):
        J[3 + 3 * i : 6 + 3 * i, :3] = c_block(phi, r)
    return J


def jr(xi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the SE_k(3) right Jacobian J_r(\xi) = J_l(-\xi).
    Args:
        - xi: tangent vector, shape (3 + 3 * k,)
    Returns:
        - J_r: block lower-triangular right Jacobian, shape (3 + 3 * k, 3 + 3 * k)
    """
    return jl(-np.asarray(xi, dtype=float))


def jl_inv(xi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the inverse SE_k(3) left Jacobian J_l(\xi)^{-1} with off-diagonal blocks
    -J_l^{-1}(\phi) C(\phi, \rho_i) J_l^{-1}(\phi).
    Args:
        - xi: tangent vector, shape (3 + 3 * k,)
    Returns:
        - J_l_inv: inverse left Jacobian matrix, shape (3 + 3 * k, 3 + 3 * k)
    """
    phi, rho = _columns(xi)
    Ji = so3.jl_inv(phi)
    n = 3 + 3 * len(rho)
    J = np.zeros((n, n))
    J[:3, :3] = Ji
    # Batched c_block(phi, r) over all k columns sharing one angle and [phi]_x.
    c1, c2, c3 = c_coefficients(math.sqrt(phi @ phi))
    P = so3.skew(phi)
    x, y, z = rho.T
    Pr = np.zeros((len(rho), 3, 3))  # (k, 3, 3)
    Pr[:, 0, 1], Pr[:, 0, 2], Pr[:, 1, 0], Pr[:, 1, 2], Pr[:, 2, 0], Pr[:, 2, 1] = -z, y, z, -x, -y, x
    PPr, PrP = P @ Pr, Pr @ P
    PPrP = PPr @ P
    C = 0.5 * Pr + c1 * (PPr + PrP + PPrP) + c2 * (P @ PPr + PrP @ P - 3 * PPrP) + c3 * (PPrP @ P + P @ PPrP)
    J[3:, :3] = (-Ji @ C @ Ji).reshape(-1, 3)  # (3 * k, 3)
    for i in range(len(rho)):
        rows = slice(3 + 3 * i, 6 + 3 * i)
        J[rows, rows] = Ji
    return J


def jr_inv(xi: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the inverse SE_k(3) right Jacobian J_r(\xi)^{-1} = J_l^{-1}(-\xi).
    Args:
        - xi: tangent vector, shape (3 + 3 * k,)
    Returns:
        - J_r_inv: inverse right Jacobian matrix, shape (3 + 3 * k, 3 + 3 * k)
    """
    return jl_inv(-np.asarray(xi, dtype=float))


def bracket(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the se_k(3) Lie bracket [\xi, \eta] = (\phi \times \psi, \phi \times \sigma_i - \psi \times \rho_i).
    Args:
        - xi: first tangent vector (\phi, \rho_1, ..., \rho_k), shape (3 + 3 * k,)
        - eta: second tangent vector (\psi, \sigma_1, ..., \sigma_k), shape (3 + 3 * k,)
    Returns:
        - ad_xi_eta: Lie bracket [\xi, \eta], shape (3 + 3 * k,)
    """
    phi, rho = _columns(xi)
    psi, sigma = _columns(eta)
    return np.concatenate([np.cross(phi, psi), (np.cross(phi, sigma) - np.cross(psi, rho)).ravel()])
