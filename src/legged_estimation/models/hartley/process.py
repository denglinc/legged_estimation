r"""
Process model of Hartley et al. (RSS 2018, IJRR 2020): exact zero-order-hold propagation on SE_{2+m}(3), left-invariant
Van Loan transition and discrete covariance (\Phi^L, Q^L), world-frame mapping (\Phi_k, Q_k), and contact augmentation.

    f_k(X, \theta) = (R \Gamma_0, v + R \Gamma_1 \hat a + g dt, p + dt v + R \Gamma_2 \hat a + 1/2 g dt^2, p_{c_i})
    f_k(Exp(\delta) X) = Exp(\Phi_g \delta) f_k(X)
    f_k(X, \theta + \delta\theta) \approx f_k(X, \theta) Exp(B \delta\theta)
    \Phi_k = T_{k+1} \Phi^L T_k^{-1},  Q_k = T_{k+1} Q^L T_{k+1}^\top

Accelerometer noise may be diagonal in B; stance slip density must be isotropic (\sigma_c^2 I, optionally scaled per
contact by s_j) so contact-frame rotation cancels out.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

from legged_estimation.lie import sek3, so3
from legged_estimation.models.hartley.state import (BASE, P_, R_, V_, State, T_matrix, ba, base_index, bw, dim,
                                                     foot)
from legged_estimation.models.sensors import GRAVITY_W, ImuNoise, SlipNoise

PSI_SERIES_ANGLE = 0.1  # |w_hat| dt below which Psi's series stops at i + j <= 8
PSI_TERMS = (8, 18)  # i + j at most this below PSI_SERIES_ANGLE, and below 1 rad


def propagate(x: State, a: np.ndarray, w: np.ndarray, dt: float) -> State:
    r"""
    Evaluates the exact zero-order-hold state propagation f_k(X, \theta) over one interval [t_k, t_{k+1}).
    Args:
        - x: state at the start of the interval
        - a: specific force reading in B, in m/s^2, shape (3,)
        - w: angular rate reading in B, in rad/s, shape (3,)
        - dt: interval duration in s
    Returns:
        - x_next: noiseless predicted State holding the same contacts
    """
    a_hat, w_hat = a - x.b_a, w - x.b_w
    G0, G1, G2 = (so3.gamma(n, w_hat, dt) for n in range(3))
    R = x.R_WB
    return State(R_WB=R @ G0, v=x.v + R @ (G1 @ a_hat) + GRAVITY_W * dt,
                 p=x.p + dt * x.v + R @ (G2 @ a_hat) + 0.5 * GRAVITY_W * dt * dt,
                 feet=np.array(x.feet, dtype=float).reshape(-1, 3).copy(), legs=x.legs, b_w=x.b_w.copy(),
                 b_a=x.b_a.copy())


def phi_g(dt: float, m: int) -> np.ndarray:
    r"""
    Builds the constant group-part left-increment transition matrix \Phi_g over an interval of length dt.
    Args:
        - dt: interval duration in s
        - m: number of active contacts
    Returns:
        - Phi_g: group left-increment transition matrix, shape (9 + 3 * m, 9 + 3 * m)
    """
    Phi = np.eye(BASE + 3 * m)
    G = so3.skew(GRAVITY_W)
    Phi[V_, R_] = G * dt
    Phi[P_, R_] = 0.5 * G * dt * dt
    Phi[P_, V_] = dt * np.eye(3)
    return Phi


def base_A(w_hat: np.ndarray, a_hat: np.ndarray) -> np.ndarray:
    r"""
    Builds the 15x15 continuous body-frame error dynamics matrix A^L on (R, v, p, b_\omega, b_a).
    Args:
        - w_hat: bias-corrected angular rate in B, in rad/s, shape (3,)
        - a_hat: bias-corrected specific force in B, in m/s^2, shape (3,)
    Returns:
        - A: base-and-bias continuous error dynamics matrix, shape (15, 15)
    """
    A = np.zeros((15, 15))
    W = so3.skew(w_hat)
    I3 = np.eye(3)
    A[0:3, 0:3] = -W
    A[0:3, 9:12] = -I3
    A[3:6, 0:3] = -so3.skew(a_hat)
    A[3:6, 3:6] = -W
    A[3:6, 12:15] = -I3
    A[6:9, 3:6] = I3
    A[6:9, 6:9] = -W
    return A


def A_L(w_hat: np.ndarray, a_hat: np.ndarray, m: int) -> np.ndarray:
    r"""
    Builds the full continuous body-frame error dynamics matrix A^L with -[\hat\omega]_\times on each stance contact.
    Args:
        - w_hat: bias-corrected angular rate in B, in rad/s, shape (3,)
        - a_hat: bias-corrected specific force in B, in m/s^2, shape (3,)
        - m: number of active contacts
    Returns:
        - A: continuous body-frame error dynamics matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    A = np.zeros((dim(m), dim(m)))
    idx = base_index(m)
    A[np.ix_(idx, idx)] = base_A(w_hat, a_hat)
    for j in range(m):
        A[foot(j), foot(j)] = -so3.skew(w_hat)
    return A


def foot_densities(slip: SlipNoise, m: int, scale: np.ndarray | None = None) -> np.ndarray:
    r"""
    Computes isotropic stance slip densities s_j \sigma_c^2 for each active contact column.
    Args:
        - slip: slip noise parameters (stance density must be isotropic)
        - m: number of active contacts
        - scale: positive finite per-column slip multipliers, shape (m,), or None for unit scale
    Returns:
        - densities: isotropic stance slip densities in m^2/s, shape (m,)
    """
    sc = slip.isotropic_stance()
    if scale is None:
        return np.full(m, sc)
    scale = np.asarray(scale, dtype=float)
    if scale.shape != (m,) or not np.all((scale > 0.0) & np.isfinite(scale)):
        raise ValueError(f"a slip scale must be one positive, finite number per contact column ({m}), got {scale}")
    return sc * scale


def Q_c(imu: ImuNoise, slip: SlipNoise, m: int, scale: np.ndarray | None = None) -> np.ndarray:
    r"""
    Builds the continuous body-frame noise density matrix Q_c = blockdiag(\sigma_\omega^2 I, \Sigma_a, 0,
    s_j \sigma_c^2 I, \sigma_{b_\omega}^2 I, \sigma_{b_a}^2 I).
    Args:
        - imu: continuous-time IMU noise densities
        - slip: slip noise parameters (stance density must be isotropic)
        - m: number of active contacts
        - scale: per-column stance slip multipliers, shape (m,), or None for unit scale
    Returns:
        - Qc: continuous body-frame noise density matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    sc = foot_densities(slip, m, scale)
    Q = np.zeros((dim(m), dim(m)))
    Q[R_, R_] = imu.sigma2_w * np.eye(3)
    Q[V_, V_] = np.diag(imu.sigma2_a)
    for j in range(m):
        Q[foot(j), foot(j)] = sc[j] * np.eye(3)
    Q[bw(m), bw(m)] = imu.sigma2_bw * np.eye(3)
    Q[ba(m), ba(m)] = imu.sigma2_ba * np.eye(3)
    return Q


def base_transition(w_hat: np.ndarray, a_hat: np.ndarray, dt: float, imu: ImuNoise) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Computes the 15x15 base-and-bias discrete transition \Phi^L = e^{A^L dt} and covariance Q^L via a diagonally
    preconditioned 30x30 Van Loan matrix exponential.
    Note: Scaling each block by its leading-order standard deviation preserves relative accuracy across ~15 orders of
    magnitude between velocity and position-bias blocks.
    Args:
        - w_hat: bias-corrected angular rate in B, in rad/s, shape (3,)
        - a_hat: bias-corrected specific force in B, in m/s^2, shape (3,)
        - dt: interval duration in s
        - imu: continuous-time IMU noise densities
    Returns:
        - Phi_L: discrete body-frame base-and-bias transition matrix, shape (15, 15)
        - Q_L: symmetrized discrete body-frame base-and-bias covariance, shape (15, 15)
    """
    if not dt > 0:
        raise ValueError(f"an interval must be positive, got {dt}")
    sa = float(np.max(imu.sigma2_a))
    d = np.repeat(np.sqrt([imu.sigma2_w * dt, sa * dt, sa * dt**3 / 3, imu.sigma2_bw * dt, imu.sigma2_ba * dt]), 3)
    Qc = np.diag(np.concatenate([np.full(3, imu.sigma2_w), imu.sigma2_a, np.zeros(3), np.full(3, imu.sigma2_bw),
                                 np.full(3, imu.sigma2_ba)]))
    A_s = base_A(w_hat, a_hat) * d[None, :] / d[:, None]  # (15, 15)
    Q_s = Qc / np.outer(d, d)  # (15, 15)
    M = np.zeros((30, 30))
    M[:15, :15], M[:15, 15:], M[15:, 15:] = -A_s, Q_s, A_s.T
    E = expm(M * dt)
    Phi_s = E[15:, 15:].T
    QL_s = Phi_s @ E[:15, 15:]
    Phi = Phi_s * d[:, None] / d[None, :]
    QL = QL_s * np.outer(d, d)
    return Phi, 0.5 * (QL + QL.T)


def transition_matrices(w_hat: np.ndarray, a_hat: np.ndarray, dt: float, imu: ImuNoise, slip: SlipNoise,
                        m: int, scale: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Assembles full body-frame transition \Phi^L and discrete covariance Q^L over the base, m stance contacts, and
    biases, combining the 15x15 Van Loan block with \Gamma_0^\top and s_j \sigma_c^2 dt I per contact.
    Args:
        - w_hat: bias-corrected angular rate in B, in rad/s, shape (3,)
        - a_hat: bias-corrected specific force in B, in m/s^2, shape (3,)
        - dt: interval duration in s
        - imu: continuous-time IMU noise densities
        - slip: slip noise parameters (stance density must be isotropic)
        - m: number of active contacts
        - scale: per-column stance slip multipliers, shape (m,), or None for unit scale
    Returns:
        - Phi_L: discrete body-frame transition matrix, shape (15 + 3 * m, 15 + 3 * m)
        - Q_L: discrete body-frame process covariance, shape (15 + 3 * m, 15 + 3 * m)
    """
    sc = foot_densities(slip, m, scale)
    Phi15, Q15 = base_transition(w_hat, a_hat, dt, imu)
    Phi, Q = np.zeros((dim(m), dim(m))), np.zeros((dim(m), dim(m)))
    idx = base_index(m)
    Phi[np.ix_(idx, idx)], Q[np.ix_(idx, idx)] = Phi15, Q15
    G0T = so3.gamma(0, w_hat, dt).T
    for j in range(m):
        Phi[foot(j), foot(j)] = G0T
        Q[foot(j), foot(j)] = sc[j] * dt * np.eye(3)
    return Phi, Q


def bias_block(w_hat: np.ndarray, a_hat: np.ndarray, dt: float) -> np.ndarray:
    r"""
    Evaluates the (R, v, p) x (b_\omega, b_a) sensitivity block B of \Phi^L = e^{A^L dt} satisfying
    f(X, \theta + \delta\theta) \approx f(X, \theta) Exp(B \delta\theta).
    Args:
        - w_hat: bias-corrected angular rate in B, in rad/s, shape (3,)
        - a_hat: bias-corrected specific force in B, in m/s^2, shape (3,)
        - dt: interval duration in s
    Returns:
        - B: end-of-step body-frame bias sensitivity block, shape (9, 6)
    """
    return expm(base_A(w_hat, a_hat) * dt)[0:9, 9:15]


def psi(w_hat: np.ndarray, a_hat: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates the gyro-bias sensitivity integrals \Psi_1 and \Psi_2 via their double power series in
    W = [\hat\omega]_\times (truncated at i + j <= 8 below |\hat\omega| dt = 0.1 and i + j <= 18 below 1.0).
    Note: Only defined for |\hat\omega| dt < 1.0.
    Args:
        - w_hat: bias-corrected angular rate in B, in rad/s, shape (3,)
        - a_hat: bias-corrected specific force in B, in m/s^2, shape (3,)
        - dt: interval duration in s
    Returns:
        - Psi_1: velocity gyro-bias integral matrix, shape (3, 3)
        - Psi_2: position gyro-bias integral matrix, shape (3, 3)
    """
    th = float(np.linalg.norm(w_hat)) * dt
    if th >= 1.0:
        raise ValueError(f"Psi's series is set up for |w| dt < 1, got {th}")
    K = PSI_TERMS[0] if th < PSI_SERIES_ANGLE else PSI_TERMS[1]
    W = so3.skew(w_hat)
    Wa = [np.asarray(a_hat, dtype=float)]
    Wj = [np.eye(3)]
    for _ in range(K):
        Wa.append(W @ Wa[-1])
        Wj.append(Wj[-1] @ W)
    P1, P2 = np.zeros((3, 3)), np.zeros((3, 3))
    for i in range(K + 1):
        Si = so3.skew(Wa[i])
        for j in range(K + 1 - i):
            n = i + j
            term = Si @ Wj[j] / (math.factorial(i) * math.factorial(j + 1))
            P1 += dt ** (n + 2) / (n + 2) * term
            P2 += dt ** (n + 3) / ((n + 2) * (n + 3)) * term
    return P1, P2


def world_transition(x: State, x_next: State, w_hat: np.ndarray, a_hat: np.ndarray, dt: float, imu: ImuNoise,
                     slip: SlipNoise, scale: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates the world-frame transition \Phi_k = T_{k+1} \Phi^L T_k^{-1} and exact Van Loan covariance
    Q_k = T_{k+1} Q^L T_{k+1}^\top.
    Args:
        - x: posterior state at t_k
        - x_next: prior state f_k(x) at t_{k+1}
        - w_hat: bias-corrected angular rate in B, in rad/s, shape (3,)
        - a_hat: bias-corrected specific force in B, in m/s^2, shape (3,)
        - dt: interval duration in s
        - imu: continuous-time IMU noise densities
        - slip: slip noise parameters
        - scale: per-column stance slip multipliers, shape (m,), or None for unit scale
    Returns:
        - Phi_k: world-frame discrete transition matrix, shape (15 + 3 * m, 15 + 3 * m)
        - Q_k: world-frame discrete process covariance, shape (15 + 3 * m, 15 + 3 * m)
    """
    PhiL, QL = transition_matrices(w_hat, a_hat, dt, imu, slip, x.m, scale)
    T1 = T_matrix(x_next)
    T0_inv = np.eye(dim(x.m))
    n = BASE + 3 * x.m
    T0_inv[:n, :n] = sek3.adjoint(*sek3.inverse(x.R_WB, x.T))
    return T1 @ PhiL @ T0_inv, T1 @ QL @ T1.T


def augmentation(m: int, R_WB: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Builds the covariance augmentation Jacobians (F_a, G_a) for appending a newly placed contact
    (\xi_c = \xi_p + R^+ n_y) before the bias block.
    Args:
        - m: number of contacts before augmentation
        - R_WB: posterior attitude matrix, shape (3, 3)
    Returns:
        - F_a: state-error augmentation matrix, shape (15 + 3 * (m + 1), 15 + 3 * m)
        - G_a: measurement-noise augmentation matrix, shape (15 + 3 * (m + 1), 3)
    """
    F = np.zeros((dim(m + 1), dim(m)))
    n = BASE + 3 * m
    F[:n, :n] = np.eye(n)
    F[n : n + 3, P_] = np.eye(3)
    F[n + 3 :, n:] = np.eye(6)
    G = np.zeros((dim(m + 1), 3))
    G[n : n + 3] = R_WB
    return F, G


def kept(m: int, gone: list[int]) -> list[int]:
    """
    Computes the tangent indices retained after marginalizing out removed contact columns.
    Args:
        - m: number of contacts before removal
        - gone: contact column indices to remove
    Returns:
        - indices: surviving tangent coordinate indices into size 15 + 3 * m
    """
    keep_cols = [j for j in range(m) if j not in gone]
    return [*range(BASE), *[r for j in keep_cols for r in range(BASE + 3 * j, BASE + 3 + 3 * j)],
            *range(BASE + 3 * m, BASE + 6 + 3 * m)]
