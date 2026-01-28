r"""
Process model of Bloesch et al. (RSS 2012) shared by the EKF and MHE: discrete zero-order-hold propagation, closed-form
error Jacobian F, and discrete process covariance Q.

Continuous dynamics:

    \dot v = R_WB (\tilde a - b_a - n_a) + g,  \dot R_WB = R_WB [\tilde\omega - b_\omega - n_\omega]_\times
    \dot p_{c_i} = R_WB n_{c_i},  \dot b_a = n_{b_a},  \dot b_\omega = n_{b_\omega}

Q_B is assembled in the start-of-step body frame where it is independent of attitude; the MHE uses Q_B directly and the
EKF rotates position, velocity, and contact blocks into W via Q_W = T Q_B T^\top.
"""

from __future__ import annotations

import numpy as np

from legged_estimation.lie import so3
from legged_estimation.models.bloesch.state import P_, TH_, V_, State, ba, bw, dim, foot
from legged_estimation.models.sensors import GRAVITY_W, ImuNoise, SlipNoise


def foot_densities(stance: np.ndarray, slip: SlipNoise, scale: np.ndarray | None = None) -> list[np.ndarray]:
    r"""
    Selects per-contact body-frame slip density matrices \Sigma_{c_i} over one interval (scaled stance on stance, swing
    otherwise).
    Args:
        - stance: interval stance flags (AND rule), shape (m,)
        - slip: continuous-time stance and swing slip noise densities
        - scale: per-contact stance slip multiplier, shape (m,), or None for unit scale
    Returns:
        - densities: list of m body-frame slip density matrices in m^2/s, each shape (3, 3)
    """
    stance_d, swing_d = np.diag(slip.stance), np.diag(slip.swing)
    s = np.ones(len(stance)) if scale is None else np.asarray(scale, dtype=float)
    return [s[i] * stance_d if on else swing_d for i, on in enumerate(np.asarray(stance, dtype=bool))]


def propagate(x: State, a: np.ndarray, w: np.ndarray, dt: float) -> State:
    r"""
    Propagates the state over one interval [t_k, t_{k+1}) with held IMU readings using start-of-step attitude R_WB:
    p' = p + dt v + 1/2 dt^2 (R \hat a + g), v' = v + dt (R \hat a + g), R' = R Exp(\hat\omega dt).
    Args:
        - x: state at the start of the interval
        - a: specific force reading in B, in m/s^2, shape (3,)
        - w: angular rate reading in B, in rad/s, shape (3,)
        - dt: interval duration in s
    Returns:
        - x_next: noiseless predicted State at the end of the interval
    """
    acc_w = x.R_WB @ (a - x.b_a) + GRAVITY_W
    return State(p=x.p + dt * x.v + 0.5 * dt * dt * acc_w, v=x.v + dt * acc_w,
                 R_WB=x.R_WB @ so3.exp((w - x.b_w) * dt),  # right multiplication: the gyro measures in B
                 feet=x.feet.copy(), b_a=x.b_a.copy(), b_w=x.b_w.copy())


def F_from_inputs(R_WB: np.ndarray, a_pos: np.ndarray, a_vel: np.ndarray, w: np.ndarray, dt: float,
                  m: int) -> np.ndarray:
    r"""
    Evaluates the discrete error transition matrix F of propagate from explicit position/velocity accelerations and
    angular rate.
    Note: Separate a_pos and a_vel allow observability-constrained virtual inputs; standard EKF passes a - b_a to both.
    Args:
        - R_WB: start-of-step attitude, shape (3, 3)
        - a_pos: bias-corrected specific force for position rows in B, in m/s^2, shape (3,)
        - a_vel: bias-corrected specific force for velocity rows in B, in m/s^2, shape (3,)
        - w: bias-corrected angular rate in B, in rad/s, shape (3,)
        - dt: interval duration in s
        - m: number of contacts
    Returns:
        - F: discrete error transition matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    F = np.eye(dim(m))
    F[P_, V_] = dt * np.eye(3)
    F[P_, TH_] = -0.5 * dt * dt * R_WB @ so3.skew(a_pos)
    F[P_, ba(m)] = -0.5 * dt * dt * R_WB
    F[V_, TH_] = -dt * R_WB @ so3.skew(a_vel)
    F[V_, ba(m)] = -dt * R_WB
    F[TH_, TH_] = so3.gamma(0, w, dt).T
    F[TH_, bw(m)] = -so3.gamma(1, w, dt).T
    return F


def F_matrix(x: State, a: np.ndarray, w: np.ndarray, dt: float) -> np.ndarray:
    """
    Evaluates the standard EKF error transition matrix F_k linearized at posterior state x.
    Args:
        - x: posterior state at the start of the interval
        - a: specific force reading in B, in m/s^2, shape (3,)
        - w: angular rate reading in B, in rad/s, shape (3,)
        - dt: interval duration in s
    Returns:
        - F_k: discrete error transition matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    a_hat = a - x.b_a
    return F_from_inputs(x.R_WB, a_hat, a_hat, w - x.b_w, dt, x.m)


def virtual_inputs(x_k: State, x_next: State, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Computes the virtual bias-corrected inputs (a_1^*, a_2^*, \omega^*) mapping x_k^* to x_{k+1}^* under propagate.
    Args:
        - x_k: linearization state at the start of the interval
        - x_next: linearization state at the end of the interval
        - dt: interval duration in s
    Returns:
        - a_pos: virtual specific force for position rows in B, in m/s^2, shape (3,)
        - a_vel: virtual specific force for velocity rows in B, in m/s^2, shape (3,)
        - w_star: virtual angular rate Log(R_k^{*\top} R_{k+1}^*) / dt in B, in rad/s, shape (3,)
    """
    R = x_k.R_WB
    a_pos = R.T @ ((x_next.p - x_k.p - dt * x_k.v) / (0.5 * dt * dt) - GRAVITY_W)
    a_vel = R.T @ ((x_next.v - x_k.v) / dt - GRAVITY_W)
    return a_pos, a_vel, so3.log(R.T @ x_next.R_WB) / dt


def F_constrained(x_k: State, x_next: State, dt: float) -> np.ndarray:
    r"""
    Evaluates the observability-constrained transition matrix F_k^* satisfying F_k^* U(x_k^*) = U(x_{k+1}^*).
    Args:
        - x_k: linearization state at the start of the interval
        - x_next: linearization state at the end of the interval
        - dt: interval duration in s
    Returns:
        - F_star: observability-constrained transition matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    a_pos, a_vel, w = virtual_inputs(x_k, x_next, dt)
    return F_from_inputs(x_k.R_WB, a_pos, a_vel, w, dt, x_k.m)


def _set_sym(Q: np.ndarray, rows: slice, cols: slice, block: np.ndarray) -> None:
    Q[rows, cols] = block
    Q[cols, rows] = block.T


def Q_body(x: State, w: np.ndarray, dt: float, imu: ImuNoise, slip: list[np.ndarray]) -> np.ndarray:
    r"""
    Evaluates the closed-form discrete process covariance Q_B in the start-of-step body frame of x.
    Note: Depends on x only through \hat\omega = \tilde\omega - b_\omega in \Gamma_2 and \Gamma_3.
    Args:
        - x: state at the start of the interval
        - w: angular rate reading in B, in rad/s, shape (3,)
        - dt: interval duration in s
        - imu: continuous-time IMU noise densities
        - slip: list of m body-frame contact slip density matrices, each shape (3, 3)
    Returns:
        - Q_B: body-frame discrete process covariance, shape (15 + 3 * m, 15 + 3 * m)
    """
    m = x.m
    if len(slip) != m:
        raise ValueError(f"{len(slip)} slip densities for {m} contacts")
    w_hat = w - x.b_w
    S_a = np.diag(imu.sigma2_a)
    s_ba, s_bw = imu.sigma2_ba, imu.sigma2_bw
    I3 = np.eye(3)
    G2, G3 = so3.gamma(2, w_hat, dt), so3.gamma(3, w_hat, dt)
    BA, BW = ba(m), bw(m)
    Q = np.zeros((dim(m), dim(m)))
    Q[P_, P_] = dt**3 / 3 * S_a + dt**5 / 20 * s_ba * I3
    _set_sym(Q, P_, V_, dt**2 / 2 * S_a + dt**4 / 8 * s_ba * I3)
    Q[V_, V_] = dt * S_a + dt**3 / 3 * s_ba * I3
    _set_sym(Q, P_, BA, -(dt**3) / 6 * s_ba * I3)
    _set_sym(Q, V_, BA, -(dt**2) / 2 * s_ba * I3)
    Q[TH_, TH_] = dt * imu.sigma2_w * I3 + s_bw * (G3 + G3.T)
    _set_sym(Q, TH_, BW, -s_bw * G2.T)
    for i in range(m):
        Q[foot(i), foot(i)] = dt * slip[i]
    Q[BA, BA] = dt * s_ba * I3
    Q[BW, BW] = dt * s_bw * I3
    return Q


def T_matrix(R_WB: np.ndarray, m: int) -> np.ndarray:
    r"""
    Builds T = blockdiag(R_WB, R_WB, I, R_WB, ..., R_WB, I, I) rotating body-frame (p, v, feet) residuals into W.
    Args:
        - R_WB: start-of-step attitude, shape (3, 3)
        - m: number of contacts
    Returns:
        - T: block-diagonal rotation matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    T = np.eye(dim(m))
    for blk in (P_, V_, *[foot(i) for i in range(m)]):
        T[blk, blk] = R_WB
    return T


def Q_world(x: State, w: np.ndarray, dt: float, imu: ImuNoise, slip: list[np.ndarray]) -> np.ndarray:
    r"""
    Evaluates the world-frame discrete process covariance Q_k = T Q_B T^\top at posterior state x.
    Args:
        - x: posterior state at the start of the interval
        - w: angular rate reading in B, in rad/s, shape (3,)
        - dt: interval duration in s
        - imu: continuous-time IMU noise densities
        - slip: list of m body-frame contact slip density matrices, each shape (3, 3)
    Returns:
        - Q_k: world-frame discrete process covariance, shape (15 + 3 * m, 15 + 3 * m)
    """
    T = T_matrix(x.R_WB, x.m)
    return T @ Q_body(x, w, dt, imu, slip) @ T.T
