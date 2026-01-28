r"""
State, left tangent increment, Bloesch error Jacobians, and relative foot coordinates of Hartley's SE_{2+m}(3) model:

    X = (R_WB, v, p, p_{c_{i_1}}, ..., p_{c_{i_m}}) in SE_{2+m}(3),  \theta = (b_\omega, b_a)
    x \boxplus \delta = (Exp(\delta) X, \theta + \delta\theta)
    \delta = (\delta_R, \delta_v, \delta_p, \delta_{c_i}, \delta b_\omega, \delta b_a)
    U = [[\hat g, 0], [0, 0], [0, I], [0, I], ..., [0, 0]]      \hat g = g / |g|

The invariant EKF error (\xi, \zeta) = (Log(\hat X X^{-1}), \hat\theta - \theta) equals -\delta. Relative coordinates
\zeta_{c_i} = \xi_{c_i} - \xi_p decouple unbounded base-position variance from observable blocks via the linear map D.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from legged_estimation.lie import sek3, so3
from legged_estimation.models.bloesch import state as bloesch
from legged_estimation.models.sensors import GRAVITY_NORM, GRAVITY_W

R_ = slice(0, 3)
V_ = slice(3, 6)
P_ = slice(6, 9)
BASE = 9
G_HAT = GRAVITY_W / GRAVITY_NORM  # unit gravity vector pointing down
G_HAT.setflags(write=False)


def dim(m: int) -> int:
    return 15 + 3 * m


def foot(j: int) -> slice:
    return slice(BASE + 3 * j, BASE + 3 + 3 * j)


def bw(m: int) -> slice:
    return slice(BASE + 3 * m, BASE + 3 + 3 * m)


def ba(m: int) -> slice:
    return slice(BASE + 3 + 3 * m, BASE + 6 + 3 * m)


def base_index(m: int) -> list[int]:
    return [*range(BASE), *range(BASE + 3 * m, BASE + 6 + 3 * m)]


def packed(m: int) -> int:
    return 21 + 3 * m


@dataclass(frozen=True)
class State:
    """Immutable SE_{2+m}(3) x R^6 state of Hartley's model holding active stance contacts in addition order."""

    R_WB: np.ndarray  # attitude, B to W, shape (3, 3)
    v: np.ndarray  # base velocity, W, m/s, shape (3,)
    p: np.ndarray  # base position, W, m, shape (3,)
    feet: np.ndarray  # contact points in stance, W, m, shape (m, 3), in addition order
    legs: tuple[int, ...]  # robot contact index (0..M-1) of each column
    b_w: np.ndarray  # gyroscope bias, B, rad/s, shape (3,)
    b_a: np.ndarray  # accelerometer bias, B, m/s^2, shape (3,)

    def __post_init__(self) -> None:
        if np.shape(self.feet) != (len(self.legs), 3) or len(set(self.legs)) != len(self.legs):
            raise ValueError(f"contact points of shape {np.shape(self.feet)} do not match the contacts {self.legs}")

    @property
    def m(self) -> int:
        return len(self.legs)

    @property
    def T(self) -> np.ndarray:
        """
        Stacks the SE_{2+m}(3) translation columns [v, p, feet] as rows.
        Returns:
            - T: group translation columns in W, shape (2 + m, 3)
        """
        T = np.empty((2 + self.m, 3))
        T[0], T[1], T[2:] = self.v, self.p, self.feet
        return T

    @property
    def theta(self) -> np.ndarray:
        """
        Concatenates the IMU bias vector (b_w, b_a).
        Returns:
            - theta: stacked gyroscope and accelerometer biases, shape (6,)
        """
        return np.concatenate([self.b_w, self.b_a])

    def column(self, leg: int) -> int:
        return self.legs.index(leg)

    def with_group(self, R_WB: np.ndarray, T: np.ndarray, theta: np.ndarray | None = None) -> State:
        """
        Returns a copy of the state with updated SE_{2+m}(3) group element (R_WB, T) and optional biases.
        Args:
            - R_WB: rotation matrix, shape (3, 3)
            - T: stacked columns [v, p, feet] in W, shape (2 + m, 3)
            - theta: stacked biases (b_w, b_a), shape (6,), or None to retain current biases
        Returns:
            - x_next: updated State
        """
        th = self.theta if theta is None else theta
        return State(R_WB=R_WB, v=T[0].copy(), p=T[1].copy(), feet=T[2:].copy(), legs=self.legs, b_w=th[:3].copy(),
                     b_a=th[3:].copy())

    def pack(self) -> np.ndarray:
        """
        Flattens the state into [R_WB row-major, v, p, feet, b_w, b_a].
        Returns:
            - z: packed state vector, shape (21 + 3 * m,)
        """
        return np.concatenate([self.R_WB.ravel(), self.v, self.p, np.ravel(self.feet), self.b_w, self.b_a])

    @staticmethod
    def unpack(z: np.ndarray, legs: Sequence[int]) -> State:
        """
        Reconstructs a State from its packed vector representation and active leg tuple.
        Args:
            - z: packed state vector, shape (21 + 3 * m,)
            - legs: sequence of m active robot contact indices
        Returns:
            - x: unpacked State instance
        """
        z = np.asarray(z, dtype=float).ravel()
        m = len(legs)
        if z.shape != (packed(m),):
            raise ValueError(f"a packed state with {m} contacts has {packed(m)} entries, got {z.shape}")
        f = 15 + 3 * m
        return State(R_WB=z[0:9].reshape(3, 3).copy(), v=z[9:12].copy(), p=z[12:15].copy(),
                     feet=z[15:f].reshape(m, 3).copy(), legs=tuple(legs), b_w=z[f : f + 3].copy(),
                     b_a=z[f + 3 : f + 6].copy())

    def to_bloesch(self, contacts: int) -> bloesch.State:
        """
        Exports the state into Bloesch's M-contact container with NaN entries for non-stance contacts.
        Args:
            - contacts: total number of robot contacts M
        Returns:
            - x_bloesch: Bloesch State with feet of shape (M, 3)
        """
        feet = np.full((contacts, 3), np.nan)
        for j, leg in enumerate(self.legs):
            feet[leg] = self.feet[j]
        return bloesch.State(p=self.p.copy(), v=self.v.copy(), R_WB=self.R_WB.copy(), feet=feet, b_a=self.b_a.copy(),
                             b_w=self.b_w.copy())

    @staticmethod
    def from_bloesch(x: bloesch.State, legs: tuple[int, ...]) -> State:
        """
        Extracts a Hartley State from a Bloesch State for the specified active stance legs.
        Args:
            - x: Bloesch state holding all robot contacts
            - legs: active robot contact indices in column order
        Returns:
            - x_hartley: Hartley State with m = len(legs) contacts
        """
        return State(R_WB=x.R_WB.copy(), v=x.v.copy(), p=x.p.copy(), feet=np.reshape(x.feet[list(legs)], (-1, 3)),
                     legs=tuple(legs), b_w=x.b_w.copy(), b_a=x.b_a.copy())


def boxplus(x: State, d: np.ndarray) -> State:
    r"""
    Evaluates left retraction x \boxplus \delta = (Exp(\delta_g) X, \theta + \delta\theta).
    Args:
        - x: reference state with m contacts
        - d: left tangent increment, shape (15 + 3 * m,)
    Returns:
        - x_next: retracted State
    """
    n = BASE + 3 * x.m
    R, T = sek3.compose(*sek3.exp(d[:n]), x.R_WB, x.T)
    return x.with_group(R, T, x.theta + d[n:])


def boxminus(x: State, y: State) -> np.ndarray:
    r"""
    Evaluates left tangent difference x \boxminus y = (Log(X Y^{-1}), b_x - b_y).
    Args:
        - x: target state with m contacts
        - y: reference state with identical leg ordering
    Returns:
        - d: left tangent vector x \boxminus y, shape (15 + 3 * m,)
    """
    if x.legs != y.legs:
        raise ValueError(f"different contacts: {x.legs} and {y.legs}")
    R, T = sek3.compose(x.R_WB, x.T, *sek3.inverse(y.R_WB, y.T))
    return np.concatenate([sek3.log(R, T), x.theta - y.theta])


def translate(x: State, t: np.ndarray) -> State:
    r"""
    Applies the world translation G = (I, 0, t, t, ...) shifting base position and stance contacts by t.
    Args:
        - x: state with m contacts
        - t: world translation vector in m, shape (3,)
    Returns:
        - x_trans: translated State
    """
    return State(R_WB=x.R_WB, v=x.v, p=x.p + t, feet=np.reshape(x.feet, (-1, 3)) + t, legs=x.legs, b_w=x.b_w,
                 b_a=x.b_a)


def adjoint_translation(t: np.ndarray, m: int) -> np.ndarray:
    r"""
    Builds blockdiag(Ad_G, I_6) for pure world translation G by t, coupling attitude into position and contacts via
    [t]_\times.
    Args:
        - t: world translation vector in m, shape (3,)
        - m: number of contacts
    Returns:
        - T: adjoint translation matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    T = np.eye(dim(m))
    S = so3.skew(t)
    T[P_, R_] = S
    for j in range(m):
        T[foot(j), R_] = S
    return T


def in_frame(x: State, R_z: np.ndarray, t: np.ndarray) -> State:
    """
    Transforms a state under left action by a world yaw rotation R_z about gravity and translation t.
    Args:
        - x: state in the original world frame
        - R_z: rotation matrix about gravity, shape (3, 3)
        - t: world translation in m, shape (3,)
    Returns:
        - x_frame: transformed State
    """
    return State(R_WB=R_z @ x.R_WB, v=R_z @ x.v, p=R_z @ x.p + t, feet=x.feet @ R_z.T + t, legs=x.legs, b_w=x.b_w,
                 b_a=x.b_a)


def frame_map(R_z: np.ndarray, t: np.ndarray, m: int) -> np.ndarray:
    r"""
    Builds blockdiag(Ad_G, I_6) for G = (R_z, 0, t, ..., t) mapping left-invariant errors under in_frame.
    Args:
        - R_z: rotation matrix about gravity, shape (3, 3)
        - t: world translation in m, shape (3,)
        - m: number of contacts
    Returns:
        - T: left-invariant error transformation matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    T = np.eye(dim(m))
    T[R_, R_], T[V_, V_], T[P_, P_] = R_z, R_z, R_z
    S = so3.skew(t) @ R_z
    T[P_, R_] = S
    for j in range(m):
        T[foot(j), foot(j)] = R_z
        T[foot(j), R_] = S
    return T


def adjoint(x: State) -> np.ndarray:
    r"""
    Evaluates the SE_{2+m}(3) group adjoint matrix Ad_X at x.
    Args:
        - x: state with m contacts
    Returns:
        - Ad_X: group adjoint matrix, shape (9 + 3 * m, 9 + 3 * m)
    """
    return sek3.adjoint(x.R_WB, x.T)


def T_matrix(x: State) -> np.ndarray:
    r"""
    Builds T = blockdiag(Ad_X, I_6) mapping body-frame (left-invariant) errors to world-frame (right-invariant) errors.
    Args:
        - x: state with m contacts
    Returns:
        - T: error-frame mapping matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    T = np.eye(dim(x.m))
    n = BASE + 3 * x.m
    T[:n, :n] = adjoint(x)
    return T


def U_matrix(m: int) -> np.ndarray:
    r"""
    Builds the constant unobservable subspace basis U spanning yaw about gravity (1) and world translation (3).
    Args:
        - m: number of active contacts
    Returns:
        - U: unobservable directions matrix, shape (15 + 3 * m, 4)
    """
    U = np.zeros((dim(m), 4))
    U[R_, 0] = G_HAT
    U[P_, 1:] = np.eye(3)
    for j in range(m):
        U[foot(j), 1:] = np.eye(3)
    return U


def M_matrix(x: State, contacts: int) -> np.ndarray:
    r"""
    Evaluates the first-order Jacobian M mapping Bloesch's right-attitude error (with M total contacts) to Hartley's
    left increment at x.
    Args:
        - x: state with m active contacts
        - contacts: total number of robot contacts M
    Returns:
        - M: coordinate transformation Jacobian, shape (15 + 3 * m, 15 + 3 * M)
    """
    m = x.m
    out = np.zeros((dim(m), bloesch.dim(contacts)))
    R = x.R_WB
    out[R_, bloesch.TH_] = R
    out[V_, bloesch.V_] = np.eye(3)
    out[V_, bloesch.TH_] = so3.skew(x.v) @ R
    out[P_, bloesch.P_] = np.eye(3)
    out[P_, bloesch.TH_] = so3.skew(x.p) @ R
    for j, leg in enumerate(x.legs):
        out[foot(j), bloesch.foot(leg)] = np.eye(3)
        out[foot(j), bloesch.TH_] = so3.skew(x.feet[j]) @ R
    out[bw(m), bloesch.bw(contacts)] = np.eye(3)
    out[ba(m), bloesch.ba(contacts)] = np.eye(3)
    return out


def N_matrix(x: State, contacts: int) -> np.ndarray:
    r"""
    Evaluates N = M^{-1} on active stance coordinates, mapping Hartley's left increment to Bloesch's error coordinates.
    Args:
        - x: state with m active contacts
        - contacts: total number of robot contacts M
    Returns:
        - N: inverse coordinate transformation Jacobian (zero on non-stance rows), shape (15 + 3 * M, 15 + 3 * m)
    """
    m = x.m
    out = np.zeros((bloesch.dim(contacts), dim(m)))
    out[bloesch.TH_, R_] = x.R_WB.T
    out[bloesch.V_, V_] = np.eye(3)
    out[bloesch.V_, R_] = -so3.skew(x.v)
    out[bloesch.P_, P_] = np.eye(3)
    out[bloesch.P_, R_] = -so3.skew(x.p)
    for j, leg in enumerate(x.legs):
        out[bloesch.foot(leg), foot(j)] = np.eye(3)
        out[bloesch.foot(leg), R_] = -so3.skew(x.feet[j])
    out[bloesch.bw(contacts), bw(m)] = np.eye(3)
    out[bloesch.ba(contacts), ba(m)] = np.eye(3)
    return out


def prior_covariance(x: State, P_base: np.ndarray) -> np.ndarray:
    r"""
    Maps a 15x15 base-and-bias prior covariance from Bloesch order (p, v, \theta, b_a, b_\omega) to Hartley
    left-increment order (R, v, p, b_\omega, b_a) via M_{15} P_{base} M_{15}^\top.
    Args:
        - x: prior mean state (contact columns ignored)
        - P_base: prior covariance in Bloesch base-and-bias coordinates, shape (15, 15)
    Returns:
        - P_left: prior covariance in Hartley left-increment coordinates, shape (15, 15)
    """
    base = State(R_WB=x.R_WB, v=x.v, p=x.p, feet=np.zeros((0, 3)), legs=(), b_w=x.b_w, b_a=x.b_a)
    M15 = M_matrix(base, 0)
    return M15 @ P_base @ M15.T


def observable_rows(x: State, contacts: int) -> list[int]:
    """
    Returns row indices into Bloesch's M-contact observable error corresponding to tilt, body velocity, active stance
    contacts (sorted by leg index), and biases.
    Args:
        - x: state with m active contacts
        - contacts: total number of robot contacts M
    Returns:
        - rows: list of 11 + 3 * m row indices
    """
    return [*range(5), *[5 + 3 * leg + r for leg in sorted(x.legs) for r in range(3)],
            *range(5 + 3 * contacts, 11 + 3 * contacts)]


def observable_error(x_true: bloesch.State, x_est: State) -> np.ndarray:
    r"""
    Evaluates the exact nonlinear observable error on tilt, body velocity, active stance contacts, and IMU biases.
    Args:
        - x_true: ground-truth Bloesch state holding all M contacts
        - x_est: estimated Hartley state holding m active contacts
    Returns:
        - err: exact observable error vector, shape (11 + 3 * m,)
    """
    contacts = x_true.m
    return bloesch.observable_error(x_true, x_est.to_bloesch(contacts))[observable_rows(x_est, contacts)]


def observable_jacobian(x: State) -> np.ndarray:
    r"""
    Evaluates the Jacobian J of observable_error at x with respect to the left increment \delta, satisfying J U = 0.
    Args:
        - x: linearization state with m active contacts
    Returns:
        - J: observable-quantity Jacobian, shape (11 + 3 * m, 15 + 3 * m)
    """
    m = x.m
    up = -G_HAT
    R_BW = x.R_WB.T
    J = np.zeros((11 + 3 * m, dim(m)))
    J[0:2, R_] = bloesch.tilt_basis(R_BW @ up).T @ R_BW @ so3.skew(up)
    J[2:5, V_] = R_BW
    for r, leg in enumerate(sorted(x.legs)):
        rows = slice(5 + 3 * r, 8 + 3 * r)
        J[rows, foot(x.column(leg))] = R_BW
        J[rows, P_] = -R_BW
    J[5 + 3 * m : 8 + 3 * m, ba(m)] = np.eye(3)
    J[8 + 3 * m : 11 + 3 * m, bw(m)] = np.eye(3)
    return J


def to_relative(P: np.ndarray, m: int) -> np.ndarray:
    r"""
    Transforms covariance P to relative foot coordinates \zeta = D \xi (\zeta_{c_i} = \xi_{c_i} - \xi_p) as D P D^\top.
    Args:
        - P: left-increment covariance matrix, shape (15 + 3 * m, 15 + 3 * m)
        - m: number of active contacts
    Returns:
        - P_rel: relative-coordinate covariance matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    out = P.copy()
    for j in range(m):
        out[foot(j)] -= out[P_]
    for j in range(m):
        out[:, foot(j)] -= out[:, P_]
    return out


def from_relative(Pr: np.ndarray, m: int) -> np.ndarray:
    r"""
    Transforms relative-coordinate covariance P_\zeta back to left-increment coordinates via symmetrized
    D^{-1} P_\zeta D^{-\top}.
    Args:
        - Pr: relative-coordinate covariance matrix, shape (15 + 3 * m, 15 + 3 * m)
        - m: number of active contacts
    Returns:
        - P: symmetrized left-increment covariance matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    out = Pr.copy()
    for j in range(m):
        out[foot(j)] += out[P_]
    for j in range(m):
        out[:, foot(j)] += out[:, P_]
    return 0.5 * (out + out.T)


def relative_transition(Phi: np.ndarray, m: int) -> np.ndarray:
    r"""
    Transforms a left-increment transition matrix \Phi to relative foot coordinates as D \Phi D^{-1}, enforcing an exact
    identity column on base position so position variance never leaks into observable blocks.
    Args:
        - Phi: left-increment transition matrix, shape (15 + 3 * m, 15 + 3 * m)
        - m: number of active contacts
    Returns:
        - Phi_rel: relative-coordinate transition matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    out = Phi.copy()
    for j in range(m):
        out[foot(j)] -= out[P_]
    out[:, P_] = 0.0
    out[P_, P_] = np.eye(3)
    return out
