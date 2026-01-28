r"""
Bloesch's model in CasADi: MHE residuals parameterized by tangent increments around packed reference states so that
Jacobians and exact Hessians are obtained via automatic differentiation.

A state enters as packed reference \bar x (21 + 3 * m entries: p, v, R row-major, contacts, b_a, b_\omega) plus tangent
increment \delta in R^{15+3m}, x = \bar x \boxplus \delta. Unwhitened residuals:

    e^p_j = R_j^\top (p_{j+1} - p_j - dt v_j - 1/2 dt^2 g) - 1/2 dt^2 \hat a_j
    e^v_j = R_j^\top (v_{j+1} - v_j - dt g) - dt \hat a_j
    e^\theta_j = Log(Exp(\hat\omega_j dt)^\top R_j^\top R_{j+1})
    e^{c_i}_j = R_j^\top (p_{c_i,j+1} - p_{c_i,j}),  e^b_j = b_{j+1} - b_j
    e^y_{i,j} = y_{i,j} - R_j^\top (p_{c_i,j} - p_j)
    \xi_s = (\phi(x_s) - \phi(x^a), p_s - p^a, \psi_s - \psi^a)
    \phi(x) = (R^\top \hat g, R^\top v, R^\top (p_{c_i} - p), b_a, b_\omega) in R^{12+3m}
"""

from __future__ import annotations

from dataclasses import dataclass

import casadi as ca

from legged_estimation.lie.symbolic import so3 as cso3
from legged_estimation.models.bloesch.state import UP, dim, packed
from legged_estimation.models.sensors import GRAVITY_W


@dataclass
class SymState:
    """Symbolic Bloesch state (p, v, R_WB, feet, b_a, b_w) as CasADi expressions."""

    p: ca.SX
    v: ca.SX
    R_WB: ca.SX
    feet: list[ca.SX]
    b_a: ca.SX
    b_w: ca.SX

    def pack(self) -> ca.SX:
        """
        Flattens the symbolic state into [p, v, R_WB row-major, feet, b_a, b_w].
        Returns:
            - z: packed symbolic state vector, shape (21 + 3 * m,)
        """
        return ca.vertcat(self.p, self.v, ca.reshape(self.R_WB.T, 9, 1), *self.feet, self.b_a, self.b_w)


def unpack(z: ca.SX | ca.DM, m: int) -> SymState:
    """
    Unpacks a flattened symbolic state vector into a SymState.
    Args:
        - z: packed state [p, v, R_WB row-major, feet, b_a, b_w], shape (21 + 3 * m,)
        - m: number of contacts
    Returns:
        - x: unpacked SymState slicing z
    """
    f = 15 + 3 * m
    return SymState(p=z[0:3], v=z[3:6], R_WB=ca.reshape(z[6:15], 3, 3).T,
                    feet=[z[15 + 3 * i : 18 + 3 * i] for i in range(m)], b_a=z[f : f + 3], b_w=z[f + 3 : f + 6])


def boxplus(x: SymState, d: ca.SX) -> SymState:
    r"""
    Evaluates symbolic retraction x \boxplus \delta with right attitude update R_WB Exp(\delta\theta).
    Args:
        - x: reference symbolic state with m contacts
        - d: tangent increment (p, v, \theta, c_0..c_{m-1}, b_a, b_\omega), shape (15 + 3 * m,)
    Returns:
        - x_next: retracted SymState
    """
    m = len(x.feet)
    f = 9 + 3 * m
    return SymState(p=x.p + d[0:3], v=x.v + d[3:6], R_WB=ca.mtimes(x.R_WB, cso3.exp(d[6:9])),
                    feet=[x.feet[i] + d[9 + 3 * i : 12 + 3 * i] for i in range(m)], b_a=x.b_a + d[f : f + 3],
                    b_w=x.b_w + d[f + 3 : f + 6])


def boxminus(x: SymState, y: SymState) -> ca.SX:
    r"""
    Evaluates symbolic difference x \boxminus y with attitude part Log(R_y^\top R_x).
    Args:
        - x: target symbolic state with m contacts
        - y: reference symbolic state with m contacts
    Returns:
        - d: tangent error vector x \boxminus y, shape (15 + 3 * m,)
    """
    return ca.vertcat(x.p - y.p, x.v - y.v, cso3.log(ca.mtimes(y.R_WB.T, x.R_WB)),
                      *[a - b for a, b in zip(x.feet, y.feet, strict=True)], x.b_a - y.b_a, x.b_w - y.b_w)


def propagate(x: SymState, a: ca.SX | ca.DM, w: ca.SX | ca.DM, dt: ca.SX | float) -> SymState:
    """
    Propagates a symbolic state over one IMU interval with held readings.
    Args:
        - x: symbolic state at the start of the interval
        - a: specific force reading in B, in m/s^2, shape (3,)
        - w: angular rate reading in B, in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
    Returns:
        - x_next: predicted SymState at the end of the interval
    """
    g = ca.DM(GRAVITY_W)
    acc_w = ca.mtimes(x.R_WB, a - x.b_a) + g
    return SymState(p=x.p + dt * x.v + 0.5 * dt * dt * acc_w, v=x.v + dt * acc_w,
                    R_WB=ca.mtimes(x.R_WB, cso3.exp((w - x.b_w) * dt)), feet=list(x.feet), b_a=x.b_a, b_w=x.b_w)


def transition_residual(xj: SymState, xj1: SymState, a: ca.SX | ca.DM, w: ca.SX | ca.DM,
                        dt: ca.SX | float) -> ca.SX | ca.DM:
    """
    Evaluates the unwhitened body-frame transition residual between x_j and x_{j+1}.
    Args:
        - xj: symbolic state at the start of the interval
        - xj1: symbolic state at the end of the interval
        - a: specific force reading in B, in m/s^2, shape (3,)
        - w: angular rate reading in B, in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
    Returns:
        - e: body-frame transition residual (p, v, theta, c_0..c_{m-1}, b_a, b_w), shape (15 + 3 * m,)
    """
    g = ca.DM(GRAVITY_W)
    Rt = xj.R_WB.T
    a_hat = a - xj.b_a
    w_hat = w - xj.b_w
    e_p = ca.mtimes(Rt, xj1.p - xj.p - dt * xj.v - 0.5 * dt * dt * g) - 0.5 * dt * dt * a_hat
    e_v = ca.mtimes(Rt, xj1.v - xj.v - dt * g) - dt * a_hat
    e_th = cso3.log(ca.mtimes(cso3.exp(w_hat * dt).T, ca.mtimes(Rt, xj1.R_WB)))
    e_c = [ca.mtimes(Rt, c1 - c0) for c0, c1 in zip(xj.feet, xj1.feet, strict=True)]
    return ca.vertcat(e_p, e_v, e_th, *e_c, xj1.b_a - xj.b_a, xj1.b_w - xj.b_w)


def inject(xj: SymState, u: ca.SX, a: ca.SX, w: ca.SX, dt: ca.SX) -> SymState:
    r"""
    Inverts transition_residual in its second argument, returning x_{j+1} whose body-frame transition residual from x_j
    equals u (reduces to propagate at u = 0).
    Note: Exact inverse of transition_residual for |u_\theta| < \pi - 1e-3.
    Args:
        - xj: symbolic state at the start of the interval
        - u: body-frame process residual (p, v, \theta, c_0..c_{m-1}, b_a, b_\omega), shape (15 + 3 * m,)
        - a: specific force reading in B, in m/s^2, shape (3,)
        - w: angular rate reading in B, in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
    Returns:
        - xj1: symbolic state at the end of the interval
    """
    m = len(xj.feet)
    f = 9 + 3 * m
    g = ca.DM(GRAVITY_W)
    a_hat = a - xj.b_a
    w_hat = w - xj.b_w
    return SymState(p=xj.p + dt * xj.v + 0.5 * dt * dt * g + ca.mtimes(xj.R_WB, 0.5 * dt * dt * a_hat + u[0:3]),
                    v=xj.v + dt * g + ca.mtimes(xj.R_WB, dt * a_hat + u[3:6]),
                    R_WB=ca.mtimes(ca.mtimes(xj.R_WB, cso3.exp(w_hat * dt)), cso3.exp(u[6:9])),
                    feet=[xj.feet[i] + ca.mtimes(xj.R_WB, u[9 + 3 * i : 12 + 3 * i]) for i in range(m)],
                    b_a=xj.b_a + u[f : f + 3], b_w=xj.b_w + u[f + 3 : f + 6])


def kinematic_residual(x: SymState, y: ca.SX | ca.DM) -> ca.SX | ca.DM:
    r"""
    Evaluates the unwhitened kinematic residuals y_i - R^\top (p_{c_i} - p) stacked over all m contacts.
    Args:
        - x: symbolic state with m contacts
        - y: stacked measured contact positions in B, in m, shape (3 * m,)
    Returns:
        - e_y: stacked unwhitened kinematic residuals in B, in m, shape (3 * m,)
    """
    return ca.vertcat(*[y[3 * i : 3 * i + 3] - ca.mtimes(x.R_WB.T, c - x.p) for i, c in enumerate(x.feet)])


def invariants(x: SymState) -> ca.SX | ca.DM:
    r"""
    Evaluates the observable invariant vector \phi(x) = (R^\top \hat g, R^\top v, R^\top (p_{c_i} - p), b_a, b_\omega).
    Note: Its Jacobian has rank 11 + 3 * m and annihilates the 4D unobservable subspace U(x).
    Args:
        - x: symbolic state with m contacts
    Returns:
        - phi: stacked invariant quantities, shape (12 + 3 * m,)
    """
    Rt = x.R_WB.T
    return ca.vertcat(ca.mtimes(Rt, ca.DM(UP)), ca.mtimes(Rt, x.v), *[ca.mtimes(Rt, c - x.p) for c in x.feet], x.b_a,
                      x.b_w)


def orbit_difference(x: SymState, anchor: SymState) -> ca.SX:
    r"""
    Evaluates the 4D unobservable-orbit offset (p - p^a, \psi - \psi^a) of x relative to anchor.
    Args:
        - x: symbolic state
        - anchor: arrival anchor symbolic state
    Returns:
        - orbit: world position difference in m and horizontal x-axis heading angle in rad, shape (4,)
    """
    hx, hy, ax, ay = x.R_WB[0, 0], x.R_WB[1, 0], anchor.R_WB[0, 0], anchor.R_WB[1, 0]
    return ca.vertcat(x.p - anchor.p, ca.atan2(ax * hy - ay * hx, ax * hx + ay * hy))


@dataclass(frozen=True)
class Residuals:
    """Bundle of unwhitened CasADi residual Functions parameterized by increments around packed reference states."""

    m: int
    transition: ca.Function  # (xbar_j, xbar_j1, d_j, d_j1, a, w, dt) -> e, shape (15 + 3 * m,)
    kinematic: ca.Function  # (xbar, d, y) -> e, shape (3 * m,)
    arrival: ca.Function  # (xbar, d, anchor) -> xi, shape (16 + 3 * m,)


def build_residuals(m: int) -> Residuals:
    """
    Builds the symbolic transition, kinematic, and arrival residual Functions for m contacts.
    Args:
        - m: number of contacts
    Returns:
        - residuals: Residuals bundle of CasADi Functions
    """
    n, z = dim(m), packed(m)
    xb0, xb1, anc = ca.SX.sym("xbar0", z), ca.SX.sym("xbar1", z), ca.SX.sym("anchor", z)
    d0, d1 = ca.SX.sym("d0", n), ca.SX.sym("d1", n)
    a, w, dt, y = ca.SX.sym("a", 3), ca.SX.sym("w", 3), ca.SX.sym("dt"), ca.SX.sym("y", 3 * m)
    x0, x1 = boxplus(unpack(xb0, m), d0), boxplus(unpack(xb1, m), d1)
    a0 = unpack(anc, m)
    return Residuals(
        m=m,
        transition=ca.Function("transition", [xb0, xb1, d0, d1, a, w, dt], [transition_residual(x0, x1, a, w, dt)]),
        kinematic=ca.Function("kinematic", [xb0, d0, y], [kinematic_residual(x0, y)]),
        arrival=ca.Function("arrival", [xb0, d0, anc],
                            [ca.vertcat(invariants(x0) - invariants(a0), orbit_difference(x0, a0))]),
    )

