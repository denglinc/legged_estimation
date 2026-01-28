r"""
State, tangent error coordinates, and unobservable subspace of Bloesch's model:

    x = (p, v, R_WB, p_{c_0}, ..., p_{c_{m-1}}, b_a, b_\omega)      p, v, p_{c_i} in W;  b_a, b_\omega in B
    x \boxplus \delta = (p + \delta p, v + \delta v, R_WB Exp(\delta\theta), p_{c_i} + \delta p_{c_i}, b_a + \delta b_a,
    b_\omega + \delta b_\omega)
    \delta = (\delta p, \delta v, \delta\theta, \delta p_{c_0}, ..., \delta p_{c_{m-1}}, \delta b_a, \delta b_\omega) in
    R^{15+3m}

The attitude error sits on the right in the body frame. Every robot contact remains in the state in robot contact order.

    U(x) = [[I, \hat g \times p], [0, \hat g \times v], [0, R_WB^\top \hat g], [I, \hat g \times p_{c_i}], [0, 0]]
        \hat g = (0, 0, 1)

The four columns of U span the unobservable world translation (3) and yaw rotation about gravity (1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space

from legged_estimation.lie import so3
from legged_estimation.models.sensors import GRAVITY_NORM, GRAVITY_W

P_ = slice(0, 3)
V_ = slice(3, 6)
TH_ = slice(6, 9)
BASE = 9
UP = -GRAVITY_W / GRAVITY_NORM  # \hat g of U and of the invariants: up
UP.setflags(write=False)


def dim(m: int) -> int:
    return 15 + 3 * m


def foot(i: int) -> slice:
    return slice(BASE + 3 * i, BASE + 3 + 3 * i)


def feet(m: int) -> slice:
    return slice(BASE, BASE + 3 * m)


def ba(m: int) -> slice:
    return slice(BASE + 3 * m, BASE + 3 + 3 * m)


def bw(m: int) -> slice:
    return slice(BASE + 3 + 3 * m, BASE + 6 + 3 * m)


def base_and_biases(m: int) -> list[int]:
    return [*range(BASE), *range(BASE + 3 * m, BASE + 6 + 3 * m)]


def packed(m: int) -> int:
    return 21 + 3 * m


@dataclass(frozen=True)
class State:
    """Immutable state x = (p, v, R_WB, feet, b_a, b_w) of Bloesch's model with m world-frame contacts."""

    p: np.ndarray  # base position, W, m, shape (3,)
    v: np.ndarray  # base velocity, W, m/s, shape (3,)
    R_WB: np.ndarray  # attitude, B to W, shape (3, 3)
    feet: np.ndarray  # contact points, W, m, shape (m, 3), robot contact order
    b_a: np.ndarray  # accelerometer bias, B, m/s^2, shape (3,)
    b_w: np.ndarray  # gyroscope bias, B, rad/s, shape (3,)

    @property
    def m(self) -> int:
        return len(self.feet)

    def pack(self) -> np.ndarray:
        """
        Flattens the state into [p, v, R_WB row-major, feet, b_a, b_w].
        Returns:
            - z: packed state vector, shape (21 + 3 * m,)
        """
        return np.concatenate([self.p, self.v, self.R_WB.ravel(), self.feet.ravel(), self.b_a, self.b_w])

    @staticmethod
    def unpack(z: np.ndarray, m: int) -> State:
        """
        Reconstructs a State from its packed vector representation.
        Args:
            - z: packed state vector, shape (21 + 3 * m,)
            - m: number of contacts
        Returns:
            - x: unpacked State instance
        """
        z = np.asarray(z, dtype=float).ravel()
        if z.shape != (packed(m),):
            raise ValueError(f"a packed state with {m} contacts has {packed(m)} entries, got {z.shape}")
        f = 15 + 3 * m
        return State(p=z[0:3].copy(), v=z[3:6].copy(), R_WB=z[6:15].reshape(3, 3).copy(),
                     feet=z[15:f].reshape(m, 3).copy(), b_a=z[f : f + 3].copy(), b_w=z[f + 3 : f + 6].copy())


def boxplus(x: State, d: np.ndarray) -> State:
    r"""
    Evaluates x \boxplus \delta with additive vector increments and right attitude update R_WB Exp(\delta\theta).
    Args:
        - x: reference state with m contacts
        - d: tangent error increment, shape (15 + 3 * m,)
    Returns:
        - x_next: retracted State
    """
    m = x.m
    return State(p=x.p + d[P_], v=x.v + d[V_], R_WB=x.R_WB @ so3.exp(d[TH_]),
                 feet=x.feet + d[feet(m)].reshape(m, 3), b_a=x.b_a + d[ba(m)], b_w=x.b_w + d[bw(m)])


def boxminus(x: State, y: State) -> np.ndarray:
    r"""
    Evaluates \delta = x \boxminus y such that y \boxplus \delta = x, with \delta\theta = Log(R_WB(y)^\top R_WB(x)).
    Args:
        - x: target state with m contacts
        - y: reference state with m contacts
    Returns:
        - d: tangent error vector x \boxminus y, shape (15 + 3 * m,)
    """
    m = x.m
    if y.m != m:
        raise ValueError(f"states with {m} and {y.m} contacts")
    d = np.empty(dim(m))
    d[P_] = x.p - y.p
    d[V_] = x.v - y.v
    d[TH_] = so3.log(y.R_WB.T @ x.R_WB)
    d[feet(m)] = (x.feet - y.feet).ravel()
    d[ba(m)] = x.b_a - y.b_a
    d[bw(m)] = x.b_w - y.b_w
    return d


def in_frame(x: State, R_z: np.ndarray, t: np.ndarray) -> State:
    """
    Transforms a state under a world-frame yaw rotation R_z about gravity and translation t.
    Args:
        - x: state in the original world frame
        - R_z: rotation matrix about gravity, shape (3, 3)
        - t: world translation in m, shape (3,)
    Returns:
        - x_frame: transformed State
    """
    return State(p=R_z @ x.p + t, v=R_z @ x.v, R_WB=R_z @ x.R_WB, feet=x.feet @ R_z.T + t, b_a=x.b_a, b_w=x.b_w)


def frame_map(R_z: np.ndarray, m: int) -> np.ndarray:
    """
    Builds the linear map induced on tangent error coordinates by in_frame (R_z on p, v, feet; I on attitude/biases).
    Args:
        - R_z: rotation matrix about gravity, shape (3, 3)
        - m: number of contacts
    Returns:
        - T: block-diagonal error transformation matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    T = np.eye(dim(m))
    T[P_, P_], T[V_, V_] = R_z, R_z
    for i in range(m):
        T[foot(i), foot(i)] = R_z
    return T


def U_matrix(x: State) -> np.ndarray:
    r"""
    Evaluates the unobservable subspace matrix U(x) spanning world translations (3) and yaw rotation about gravity (1).
    Args:
        - x: state with m contacts
    Returns:
        - U: unobservable directions matrix, shape (15 + 3 * m, 4)
    """
    U = np.zeros((dim(x.m), 4))
    U[P_, :3] = np.eye(3)
    U[P_, 3] = np.cross(UP, x.p)
    U[V_, 3] = np.cross(UP, x.v)
    U[TH_, 3] = x.R_WB.T @ UP
    for i in range(x.m):
        U[foot(i), :3] = np.eye(3)
        U[foot(i), 3] = np.cross(UP, x.feet[i])
    return U


def observable_basis(x: State) -> np.ndarray:
    """
    Computes an orthonormal basis for the (11 + 3 * m)-dimensional subspace orthogonal to U(x).
    Args:
        - x: state with m contacts
    Returns:
        - B_obs: orthonormal observable-subspace basis, shape (15 + 3 * m, 11 + 3 * m)
    """
    return null_space(U_matrix(x).T)


def tilt_basis(z: np.ndarray) -> np.ndarray:
    """
    Constructs an orthonormal basis for the 2D plane orthogonal to a unit vector z.
    Args:
        - z: unit vector, shape (3,)
    Returns:
        - B: orthonormal basis columns, shape (3, 2)
    """
    a = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b1 = np.cross(z, a)
    b1 /= np.linalg.norm(b1)
    return np.stack([b1, np.cross(z, b1)], axis=1)


def observable_error(x_true: State, x_est: State) -> np.ndarray:
    r"""
    Evaluates the exact nonlinear error on the 11 + 3 * m world-frame-invariant observable quantities (tilt, body
    velocity, body-frame contact vectors, and IMU biases).
    Note: Exact nonlinear invariants stay immune to large position and yaw drift, avoiding O(\psi^2) yaw leakage.
    Args:
        - x_true: ground-truth state with m contacts
        - x_est: estimated state with m contacts
    Returns:
        - err: observable error [e_tilt (2), e_v (3), e_c (3 * m), e_ba (3), e_bw (3)], shape (11 + 3 * m,)
    """
    B = tilt_basis(x_est.R_WB.T @ UP)  # (3, 2)
    return np.concatenate([
        B.T @ ((x_true.R_WB - x_est.R_WB).T @ UP),
        x_true.R_WB.T @ x_true.v - x_est.R_WB.T @ x_est.v,
        ((x_true.feet - x_true.p) @ x_true.R_WB - (x_est.feet - x_est.p) @ x_est.R_WB).ravel(),  # (3 * m,)
        x_true.b_a - x_est.b_a,
        x_true.b_w - x_est.b_w,
    ])


def observable_jacobian(x: State) -> np.ndarray:
    r"""
    Evaluates the Jacobian J of observable_error at x with respect to \delta (x_true = x \boxplus \delta), satisfying
    J U(x) = 0.
    Args:
        - x: linearization state with m contacts
    Returns:
        - J: observable-quantity Jacobian, shape (11 + 3 * m, 15 + 3 * m)
    """
    m = x.m
    R_BW = x.R_WB.T
    z = R_BW @ UP
    J = np.zeros((11 + 3 * m, dim(m)))
    J[0:2, TH_] = tilt_basis(z).T @ so3.skew(z)  # Exp(d theta)^T z = z + z x d theta
    J[2:5, V_] = R_BW
    J[2:5, TH_] = so3.skew(R_BW @ x.v)
    r = (x.feet - x.p) @ x.R_WB  # (m, 3)
    for i in range(m):
        rows = slice(5 + 3 * i, 8 + 3 * i)
        J[rows, P_] = -R_BW
        J[rows, TH_] = so3.skew(r[i])
        J[rows, foot(i)] = R_BW
    J[5 + 3 * m : 8 + 3 * m, ba(m)] = np.eye(3)
    J[8 + 3 * m : 11 + 3 * m, bw(m)] = np.eye(3)
    return J
