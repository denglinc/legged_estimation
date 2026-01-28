r"""
Hartley's model in CasADi: symbolic SE_{2+m}(3) x R^6 state, left retraction, exact zero-order-hold propagation, and
unwhitened MHE residuals for automatic differentiation and code generation.

A state is packed as [R_WB row-major (9), v (3), p (3), contacts (3 * m), b_\omega (3), b_a (3)] of length 21 + 3 * m:

    r = Log(f_j(X_j)^{-1} X_{j+1}),  e^f_j = (r, b_{j+1} - b_j)
    e^y_i = y_i - R^\top (p_{c_i} - p)
    \partial r / \partial \delta_j = -J_r^{-1}(r) Ad_{X_{j+1}}^{-1} \Phi_g,
    \partial r / \partial \delta b_j = -J_l^{-1}(r) B_j,
    \partial r / \partial \delta_{j+1} = J_r^{-1}(r) Ad_{X_{j+1}}^{-1}
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import casadi as ca

from legged_estimation.lie.symbolic import sek3 as csek3
from legged_estimation.lie.symbolic import so3 as cso3
from legged_estimation.models.hartley.process import PSI_TERMS
from legged_estimation.models.sensors import GRAVITY_W


@dataclass
class SymState:
    """Symbolic Hartley state on SE_{2+m}(3) x R^6 as CasADi expressions."""

    R_WB: ca.SX
    v: ca.SX
    p: ca.SX
    feet: list
    b_w: ca.SX
    b_a: ca.SX

    @property
    def cols(self) -> list:
        return [self.v, self.p, *self.feet]

    def pack(self) -> ca.SX:
        """
        Flattens the symbolic state into [R_WB row-major, v, p, feet, b_w, b_a].
        Returns:
            - z: packed symbolic state vector, shape (21 + 3 * m,)
        """
        return ca.vertcat(ca.reshape(self.R_WB.T, 9, 1), self.v, self.p, *self.feet, self.b_w, self.b_a)


def unpack(z: ca.SX | ca.DM, m: int) -> SymState:
    """
    Unpacks a flattened symbolic state vector into a SymState.
    Args:
        - z: packed state [R_WB row-major, v, p, feet, b_w, b_a], shape (21 + 3 * m,)
        - m: number of active contacts
    Returns:
        - x: unpacked SymState slicing z
    """
    f = 15 + 3 * m
    return SymState(R_WB=ca.reshape(z[0:9], 3, 3).T, v=z[9:12], p=z[12:15],
                    feet=[z[15 + 3 * i : 18 + 3 * i] for i in range(m)], b_w=z[f : f + 3], b_a=z[f + 3 : f + 6])


def with_group(x: SymState, R: ca.SX, cols: list, b_w: ca.SX | None = None, b_a: ca.SX | None = None) -> SymState:
    """
    Returns a copy of x with updated group element (R, cols) and optional symbolic biases.
    Args:
        - x: reference symbolic state
        - R: rotation matrix, shape (3, 3)
        - cols: list of 2 + m translation columns [v, p, *feet], each shape (3,)
        - b_w: gyroscope bias in B, shape (3,), or None to retain x.b_w
        - b_a: accelerometer bias in B, shape (3,), or None to retain x.b_a
    Returns:
        - x_next: updated SymState
    """
    return SymState(R, cols[0], cols[1], list(cols[2:]), x.b_w if b_w is None else b_w, x.b_a if b_a is None else b_a)


def boxplus(x: SymState, d: ca.SX) -> SymState:
    r"""
    Evaluates symbolic left retraction x \boxplus \delta = (Exp(\delta_g) X, b + \delta b).
    Args:
        - x: reference symbolic state with m contacts
        - d: left tangent increment (\delta_R, \delta_v, \delta_p, \delta_{c_i}, \delta b_\omega, \delta b_a),
          shape (15 + 3 * m,)
    Returns:
        - x_next: retracted SymState
    """
    n = 9 + 3 * len(x.feet)
    R, cols = csek3.compose(*csek3.exp(d[0:n]), x.R_WB, x.cols)
    return with_group(x, R, cols, x.b_w + d[n : n + 3], x.b_a + d[n + 3 : n + 6])


def boxminus(x: SymState, y: SymState) -> ca.SX:
    r"""
    Evaluates symbolic left difference x \boxminus y = (Log(X Y^{-1}), b_x - b_y).
    Args:
        - x: target symbolic state with m contacts
        - y: reference symbolic state with m contacts
    Returns:
        - d: left tangent difference vector, shape (15 + 3 * m,)
    """
    R, cols = csek3.compose(x.R_WB, x.cols, *csek3.inverse(y.R_WB, y.cols))
    return ca.vertcat(csek3.log(R, cols), x.b_w - y.b_w, x.b_a - y.b_a)


def propagate(x: SymState, a: ca.SX | ca.DM, w: ca.SX | ca.DM, dt: ca.SX | float) -> SymState:
    r"""
    Evaluates the exact symbolic zero-order-hold propagation step f_k(X, b).
    Args:
        - x: symbolic state at the start of the interval
        - a: specific force reading in B, in m/s^2, shape (3,)
        - w: angular rate reading in B, in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
    Returns:
        - x_next: predicted SymState holding the same contacts
    """
    g_w = ca.DM(GRAVITY_W)
    a_hat, w_hat = a - x.b_a, w - x.b_w
    R = x.R_WB
    return SymState(R_WB=ca.mtimes(R, cso3.gamma(0, w_hat, dt)),
                    v=x.v + ca.mtimes(R, ca.mtimes(cso3.gamma(1, w_hat, dt), a_hat)) + g_w * dt,
                    p=x.p + dt * x.v + ca.mtimes(R, ca.mtimes(cso3.gamma(2, w_hat, dt), a_hat)) + 0.5 * g_w * dt * dt,
                    feet=list(x.feet), b_w=x.b_w, b_a=x.b_a)


def adjoint_inv(R: ca.SX, cols: list) -> ca.SX:
    r"""
    Evaluates the symbolic inverse adjoint Ad_X^{-1} = Ad_{X^{-1}} with R^\top on the diagonal and -R^\top [t_i]_\times
    in the first block column.
    Args:
        - R: rotation of X from B to W, shape (3, 3)
        - cols: list of k world-frame translation columns, each shape (3,)
    Returns:
        - Ad_inv: inverse adjoint matrix, shape (3 + 3 * k, 3 + 3 * k)
    """
    k = len(cols)
    Ad = ca.SX.zeros(3 + 3 * k, 3 + 3 * k)
    Ad[0:3, 0:3] = R.T
    for i, t in enumerate(cols):
        rows = slice(3 + 3 * i, 6 + 3 * i)
        Ad[rows, rows] = R.T
        Ad[rows, 0:3] = -ca.mtimes(R.T, cso3.skew(t))
    return Ad


def psi(w_hat: ca.SX, a_hat: ca.SX, dt: ca.SX) -> tuple[ca.SX, ca.SX]:
    r"""
    Evaluates symbolic gyro-bias sensitivity integrals \Psi_1 and \Psi_2 via the fixed-order double series i + j <= 8.
    Note: Exact to machine precision for |\hat\omega| dt < 0.1.
    Args:
        - w_hat: bias-corrected angular rate in B, in rad/s, shape (3,)
        - a_hat: bias-corrected specific force in B, in m/s^2, shape (3,)
        - dt: interval duration in s, shape ()
    Returns:
        - Psi_1: symbolic velocity gyro-bias integral matrix, shape (3, 3)
        - Psi_2: symbolic position gyro-bias integral matrix, shape (3, 3)
    """
    terms = PSI_TERMS[0]
    W = cso3.skew(w_hat)
    Wa, Wj = [a_hat], [ca.SX.eye(3)]
    for _ in range(terms):
        Wa.append(ca.mtimes(W, Wa[-1]))
        Wj.append(ca.mtimes(Wj[-1], W))
    P1, P2 = ca.SX.zeros(3, 3), ca.SX.zeros(3, 3)
    for i in range(terms + 1):
        Si = cso3.skew(Wa[i])
        for j in range(terms + 1 - i):
            n = i + j
            term = ca.mtimes(Si, Wj[j]) / (math.factorial(i) * math.factorial(j + 1))
            P1 += dt ** (n + 2) / (n + 2) * term
            P2 += dt ** (n + 3) / ((n + 2) * (n + 3)) * term
    return P1, P2


def bias_block(w_hat: ca.SX, a_hat: ca.SX, dt: ca.SX, m: int) -> ca.SX:
    r"""
    Evaluates the symbolic group-rows bias sensitivity matrix B using \Gamma_n and \Psi_{1,2} (zero on contact rows).
    Args:
        - w_hat: bias-corrected angular rate in B, in rad/s, shape (3,)
        - a_hat: bias-corrected specific force in B, in m/s^2, shape (3,)
        - dt: interval duration in s, shape ()
        - m: number of active contacts
    Returns:
        - B: group-by-bias sensitivity matrix, columns (b_w, b_a), shape (9 + 3 * m, 6)
    """
    G0T = cso3.gamma(0, w_hat, dt).T
    G1, G2 = cso3.gamma(1, w_hat, dt), cso3.gamma(2, w_hat, dt)
    P1, P2 = psi(w_hat, a_hat, dt)
    B = ca.SX.zeros(9 + 3 * m, 6)
    B[0:3, 0:3] = -ca.mtimes(G0T, G1)
    B[3:6, 0:3], B[3:6, 3:6] = ca.mtimes(G0T, P1), -ca.mtimes(G0T, G1)
    B[6:9, 0:3], B[6:9, 3:6] = ca.mtimes(G0T, P2), -ca.mtimes(G0T, G2)
    return B


def transition_residual(xj: SymState, xj1: SymState, a: ca.SX | ca.DM, w: ca.SX | ca.DM,
                        dt: ca.SX | float) -> ca.SX | ca.DM:
    r"""
    Evaluates the unwhitened transition residual (Log(f_j(X_j)^{-1} X_{j+1}), b_{j+1} - b_j).
    Args:
        - xj: symbolic state at the start of the interval
        - xj1: symbolic state at the end of the interval with matching contact columns
        - a: specific force reading in B, in m/s^2, shape (3,)
        - w: angular rate reading in B, in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
    Returns:
        - e: end-of-step body-frame transition residual (R, v, p, c_i, b_w, b_a), shape (15 + 3 * m,)
    """
    F = propagate(xj, a, w, dt)
    R, cols = csek3.compose(*csek3.inverse(F.R_WB, F.cols), xj1.R_WB, xj1.cols)
    return ca.vertcat(csek3.log(R, cols), xj1.b_w - xj.b_w, xj1.b_a - xj.b_a)


def kinematic_residual(x: SymState, y: ca.SX | ca.DM) -> ca.SX | ca.DM:
    r"""
    Evaluates the unwhitened kinematic residuals y_i - R^\top (p_{c_i} - p) stacked in contact-column order.
    Args:
        - x: symbolic state with m contacts
        - y: stacked measured contact positions in B, in m, shape (3 * m,)
    Returns:
        - e_y: stacked unwhitened kinematic residuals in B, in m, shape (3 * m,)
    """
    return ca.vertcat(*[y[3 * i : 3 * i + 3] - ca.mtimes(x.R_WB.T, c - x.p) for i, c in enumerate(x.feet)])


@dataclass(frozen=True)
class Residuals:
    """Bundle of unwhitened CasADi residual Functions parameterized by left increments around reference states."""

    m: int
    transition: ca.Function  # (xbar_j, xbar_j1, d_j, d_j1, a, w, dt) -> e, shape (15 + 3 * m,)
    kinematic: ca.Function  # (xbar, d, y) -> e, shape (3 * m,)
    arrival: ca.Function  # (xbar, d, anchor) -> xi, shape (15 + 3 * m,)


def build_residuals(m: int) -> Residuals:
    """
    Builds the symbolic transition, kinematic, and arrival residual Functions for m active contacts.
    Args:
        - m: number of active contacts
    Returns:
        - residuals: Residuals bundle of CasADi Functions
    """
    n, z = 15 + 3 * m, 21 + 3 * m
    xb0, xb1, anc = ca.SX.sym("xbar0", z), ca.SX.sym("xbar1", z), ca.SX.sym("anchor", z)
    d0, d1 = ca.SX.sym("d0", n), ca.SX.sym("d1", n)
    a, w, dt, y = ca.SX.sym("a", 3), ca.SX.sym("w", 3), ca.SX.sym("dt"), ca.SX.sym("y", 3 * m)
    x0, x1 = boxplus(unpack(xb0, m), d0), boxplus(unpack(xb1, m), d1)
    return Residuals(
        m=m,
        transition=ca.Function("transition", [xb0, xb1, d0, d1, a, w, dt], [transition_residual(x0, x1, a, w, dt)]),
        kinematic=ca.Function("kinematic", [xb0, d0, y], [kinematic_residual(x0, y)]),
        arrival=ca.Function("arrival", [xb0, d0, anc], [boxminus(x0, unpack(anc, m))]),
    )
