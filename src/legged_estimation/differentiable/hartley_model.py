r"""
Fixed-slot JAX implementation of Hartley's SE_{2+M}(3) x R^6 contact-aided model.
Allocates M fixed contact slots in robot order with an active-slot mask, decoupling inactive slots to identity
transitions and zero process noise while evaluating base/bias \Phi^L and Q^L via scaled Van Loan matrix exponentials.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl

from legged_estimation.differentiable import lie
from legged_estimation.differentiable.params import Noise
from legged_estimation.models.sensors import GRAVITY_W

G = jnp.asarray(GRAVITY_W)
R_, V_, P_ = slice(0, 3), slice(3, 6), slice(6, 9)
BASE = 9


def dim(m: int) -> int:
    return 15 + 3 * m


def foot(j: int) -> slice:
    return slice(BASE + 3 * j, BASE + 3 + 3 * j)


def bw(m: int) -> slice:
    return slice(BASE + 3 * m, BASE + 3 + 3 * m)


def ba(m: int) -> slice:
    return slice(BASE + 3 + 3 * m, BASE + 6 + 3 * m)


def base_index(m: int) -> jnp.ndarray:
    """
    Constructs the tangent index vector for (R, v, p, b_w, b_a) in an m-slot state.
    Args:
        - m: total number of contact slots
    Returns:
        - idx: base and bias coordinate indices, shape (15,)
    """
    return jnp.concatenate([jnp.arange(BASE), jnp.arange(BASE + 3 * m, BASE + 6 + 3 * m)])


class State(NamedTuple):
    """Fixed-slot Hartley state on SE_{2+M}(3) x R^6 with M contact slots in robot order."""

    R: jnp.ndarray  # attitude R_WB, (3, 3)
    v: jnp.ndarray  # base velocity, W, (3,)
    p: jnp.ndarray  # base position, W, (3,)
    feet: jnp.ndarray  # contact points, W, robot order, (M, 3); a placeholder in a slot outside the state
    b_w: jnp.ndarray  # gyroscope bias, B, (3,)
    b_a: jnp.ndarray  # accelerometer bias, B, (3,)


def columns(x: State) -> jnp.ndarray:
    """
    Stacks the SE_{2+M}(3) translation columns (v, p, feet) as rows.
    Args:
        - x: fixed-slot Hartley state with M contact slots
    Returns:
        - T: stacked group translation rows, shape (2 + M, 3)
    """
    return jnp.concatenate([x.v[None], x.p[None], x.feet])  # (2 + M, 3)


def from_numpy(x: object, slots: int) -> State:
    """
    Converts a variable-contact NumPy Hartley State into an M-slot JAX State with base position in inactive slots.
    Args:
        - x: variable-size models.hartley.state.State instance
        - slots: total robot contact slots M
    Returns:
        - state: fixed-slot JAX State with M contact slots
    """
    feet = jnp.tile(jnp.asarray(x.p), (slots, 1))
    for j, leg in enumerate(x.legs):
        feet = feet.at[leg].set(jnp.asarray(x.feet[j]))
    return State(jnp.asarray(x.R_WB), jnp.asarray(x.v), jnp.asarray(x.p), feet, jnp.asarray(x.b_w),
                 jnp.asarray(x.b_a))


def slot_mask(active: jnp.ndarray) -> jnp.ndarray:
    """
    Builds the tangent coordinate mask keeping base, biases, and active contact slots.
    Args:
        - active: boolean active-slot mask, shape (M,)
    Returns:
        - mask: boolean tangent coordinate mask, shape (15 + 3M,)
    """
    M = active.shape[0]
    return jnp.concatenate([jnp.ones(BASE, dtype=bool), jnp.repeat(active, 3), jnp.ones(6, dtype=bool)]).reshape(
        dim(M))


def decouple(P: jnp.ndarray, active: jnp.ndarray) -> jnp.ndarray:
    """
    Replaces rows and columns of inactive contact slots in P with identity rows and columns.
    Args:
        - P: full-slot covariance matrix, shape (15 + 3M, 15 + 3M)
        - active: boolean active-slot mask, shape (M,)
    Returns:
        - P_dec: block-decoupled covariance matrix, shape (15 + 3M, 15 + 3M)
    """
    keep = slot_mask(active)
    both = keep[:, None] & keep[None, :]
    return jnp.where(both, P, 0.0) + jnp.diag(jnp.where(keep, 0.0, 1.0))


def boxplus(x: State, d: jnp.ndarray) -> State:
    r"""
    Evaluates the left-invariant retraction x \boxplus \delta = (Exp(\delta_\xi) X, \theta + \delta_\theta).
    Args:
        - x: reference state with M contact slots
        - d: left-invariant world tangent increment, shape (15 + 3M,)
    Returns:
        - x_new: retracted state with M contact slots
    """
    M = x.feet.shape[0]
    n = BASE + 3 * M
    R, T = lie.compose(*lie.sek3_exp(d[:n]), x.R, columns(x))
    return State(R, T[0], T[1], T[2:], x.b_w + d[n:n + 3], x.b_a + d[n + 3:n + 6])


def translate(x: State, t: jnp.ndarray) -> State:
    """
    Applies a world-frame spatial translation t to the base position and all M contact slots.
    Args:
        - x: state with M contact slots
        - t: world translation vector in m, shape (3,)
    Returns:
        - x_trans: translated state G x
    """
    return State(x.R, x.v, x.p + t, x.feet + t, x.b_w, x.b_a)


def propagate(x: State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray) -> State:
    """
    Propagates the state across one IMU interval via exact zero-order-hold SE_{2+M}(3) integration.
    Args:
        - x: start-of-interval state with M contact slots
        - a: body-frame specific force reading in m/s^2, shape (3,)
        - w: body-frame angular velocity reading in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
    Returns:
        - x_next: propagated state at end of interval
    """
    a_hat, w_hat = a - x.b_a, w - x.b_w
    G0, G1, G2 = (lie.gamma(n, w_hat, dt) for n in range(3))
    R = x.R
    return State(R @ G0, x.v + R @ (G1 @ a_hat) + G * dt, x.p + dt * x.v + R @ (G2 @ a_hat) + 0.5 * G * dt * dt,
                 x.feet, x.b_w, x.b_a)


def base_A(w_hat: jnp.ndarray, a_hat: jnp.ndarray) -> jnp.ndarray:
    """
    Assembles the continuous-time left-invariant base/bias error dynamics matrix A^L in (R, v, p, b_w, b_a) order.
    Args:
        - w_hat: bias-corrected angular velocity in rad/s, shape (3,)
        - a_hat: bias-corrected specific force in m/s^2, shape (3,)
    Returns:
        - A: continuous-time left-invariant dynamics matrix, shape (15, 15)
    """
    W = lie.skew(w_hat)
    I3 = jnp.eye(3)
    A = jnp.zeros((15, 15))
    A = A.at[0:3, 0:3].set(-W).at[0:3, 9:12].set(-I3)
    A = A.at[3:6, 0:3].set(-lie.skew(a_hat)).at[3:6, 3:6].set(-W).at[3:6, 12:15].set(-I3)
    return A.at[6:9, 3:6].set(I3).at[6:9, 6:9].set(-W)


def base_transition(w_hat: jnp.ndarray, a_hat: jnp.ndarray, dt: jnp.ndarray,
                    v: Noise) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""
    Evaluates left-invariant base/bias transition \Phi^L and discrete covariance Q^L via scaled Van Loan expm.
    Args:
        - w_hat: bias-corrected angular velocity in rad/s, shape (3,)
        - a_hat: bias-corrected specific force in m/s^2, shape (3,)
        - dt: interval duration in s, shape ()
        - v: noise variances pytree
    Returns:
        - Phi: left-invariant base/bias transition matrix, shape (15, 15)
        - QL: symmetrized left-invariant base/bias process covariance, shape (15, 15)
    """
    sa = jnp.max(v.sigma2_a)
    d = jax.lax.stop_gradient(jnp.repeat(jnp.sqrt(jnp.stack(
        [v.sigma2_w * dt, sa * dt, sa * dt**3 / 3, v.sigma2_bw * dt, v.sigma2_ba * dt])), 3))  # (15,)
    Qc = jnp.diag(jnp.concatenate([jnp.full(3, v.sigma2_w), v.sigma2_a, jnp.zeros(3), jnp.full(3, v.sigma2_bw),
                                   jnp.full(3, v.sigma2_ba)]))
    A_s = base_A(w_hat, a_hat) * d[None, :] / d[:, None]
    Q_s = Qc / jnp.outer(d, d)
    Mv = jnp.zeros((30, 30))
    Mv = Mv.at[:15, :15].set(-A_s).at[:15, 15:].set(Q_s).at[15:, 15:].set(A_s.T)
    E = jsl.expm(Mv * dt)  # (30, 30)
    Phi_s = E[15:, 15:].T
    QL_s = Phi_s @ E[:15, 15:]
    Phi = Phi_s * d[:, None] / d[None, :]
    QL = QL_s * jnp.outer(d, d)
    return Phi, 0.5 * (QL + QL.T)


def world_transition(x: State, x_next: State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray, v: Noise,
                     active: jnp.ndarray, scale: jnp.ndarray | None = None) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""
    Evaluates world-frame right-invariant transition \Phi_k and covariance Q_k with inactive slots decoupled.
    Args:
        - x: posterior state at step k with M contact slots
        - x_next: propagated prior state at step k + 1 with M contact slots
        - a: body-frame specific force reading in m/s^2, shape (3,)
        - w: body-frame angular velocity reading in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
        - v: noise variances pytree
        - active: boolean mask of slots active over the interval, shape (M,)
        - scale: optional per-slot stance slip density multiplier (defaults to ones), shape (M,)
    Returns:
        - Phi_k: world-frame error transition matrix, shape (15 + 3M, 15 + 3M)
        - Q_k: world-frame discrete process noise covariance, shape (15 + 3M, 15 + 3M)
    """
    M = x.feet.shape[0]
    n = BASE + 3 * M
    w_hat, a_hat = w - x.b_w, a - x.b_a
    Phi15, Q15 = base_transition(w_hat, a_hat, dt, v)
    idx = base_index(M)
    PhiL = jnp.zeros((dim(M), dim(M))).at[jnp.ix_(idx, idx)].set(Phi15)
    QL = jnp.zeros((dim(M), dim(M))).at[jnp.ix_(idx, idx)].set(Q15)
    G0T = lie.gamma(0, w_hat, dt).T
    sc = v.stance[0]
    s = jnp.ones(M) if scale is None else scale
    for j in range(M):
        PhiL = PhiL.at[foot(j), foot(j)].set(G0T)
        QL = QL.at[foot(j), foot(j)].set(s[j] * sc * dt * jnp.eye(3))
    T1 = jnp.eye(dim(M)).at[:n, :n].set(lie.adjoint(x_next.R, columns(x_next)))
    T0_inv = jnp.eye(dim(M)).at[:n, :n].set(lie.adjoint(*lie.inverse(x.R, columns(x))))
    Phi = T1 @ PhiL @ T0_inv
    Q = T1 @ QL @ T1.T
    keep = slot_mask(active)
    both = keep[:, None] & keep[None, :]
    return jnp.where(both, Phi, 0.0) + jnp.diag(jnp.where(keep, 0.0, 1.0)), jnp.where(both, Q, 0.0)


def to_relative(P: jnp.ndarray, active: jnp.ndarray) -> jnp.ndarray:
    r"""
    Transforms covariance P into relative contact coordinates D P D^\top where \zeta_{c_j} = \xi_{c_j} - \xi_p.
    Args:
        - P: right-invariant world covariance, shape (15 + 3M, 15 + 3M)
        - active: boolean active-slot mask, shape (M,)
    Returns:
        - Pr: covariance in relative contact coordinates, shape (15 + 3M, 15 + 3M)
    """
    M = active.shape[0]
    out = P
    for j in range(M):
        out = out.at[foot(j)].add(-jnp.where(active[j], out[P_], 0.0))
    for j in range(M):
        out = out.at[:, foot(j)].add(-jnp.where(active[j], out[:, P_], 0.0))
    return out


def from_relative(Pr: jnp.ndarray, active: jnp.ndarray) -> jnp.ndarray:
    r"""
    Maps relative-coordinate covariance back to right-invariant coordinates via symmetrized D^{-1} P_r D^{-\top}.
    Args:
        - Pr: covariance in relative contact coordinates, shape (15 + 3M, 15 + 3M)
        - active: boolean active-slot mask, shape (M,)
    Returns:
        - P: symmetrized right-invariant covariance, shape (15 + 3M, 15 + 3M)
    """
    M = active.shape[0]
    out = Pr
    for j in range(M):
        out = out.at[foot(j)].add(jnp.where(active[j], out[P_], 0.0))
    for j in range(M):
        out = out.at[:, foot(j)].add(jnp.where(active[j], out[:, P_], 0.0))
    return 0.5 * (out + out.T)


def relative_transition(Phi: jnp.ndarray, active: jnp.ndarray) -> jnp.ndarray:
    """
    Transforms world transition Phi into relative contact coordinates D Phi D^{-1} with identity base-position column.
    Args:
        - Phi: world-frame right-invariant transition matrix, shape (15 + 3M, 15 + 3M)
        - active: boolean active-slot mask, shape (M,)
    Returns:
        - Phi_rel: transition matrix in relative contact coordinates, shape (15 + 3M, 15 + 3M)
    """
    M = active.shape[0]
    out = Phi
    for j in range(M):
        out = out.at[foot(j)].add(-jnp.where(active[j], out[P_], 0.0))
    out = out.at[:, P_].set(0.0)
    return out.at[P_, P_].set(jnp.eye(3))
