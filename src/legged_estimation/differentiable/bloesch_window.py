r"""
JAX moving-horizon window for Bloesch's model with standard boxminus or observability-preserving invariant arrival.
Evaluates body-frame IMU transition residuals, masked kinematic residuals, and arrival residuals with automatic
Jacobians at current iterates, and marginalizes oldest states via QR elimination.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl

from legged_estimation.differentiable import bloesch_model as bm
from legged_estimation.differentiable import lie
from legged_estimation.differentiable.params import Noise
from legged_estimation.differentiable.steps import kinematic_covariance
from legged_estimation.differentiable.window import Family, PIVOT_TOLERANCE
from legged_estimation.models.bloesch.state import UP as UP_NP

UP = jnp.asarray(UP_NP)


class Window(NamedTuple):
    """Bloesch sliding window of L stacked nodes, frozen transition/kinematic whiteners, and arrival factor."""

    nodes: bm.State  # stacked, leading axis L
    a: jnp.ndarray  # transitions' specific force, (L - 1, 3)
    w: jnp.ndarray  # transitions' angular rate, (L - 1, 3)
    dt: jnp.ndarray  # (L - 1,)
    Wf: jnp.ndarray  # transitions' whiteners, (L - 1, d, d)
    y: jnp.ndarray  # contact points in B, (L, m, 3)
    Wy: jnp.ndarray  # kinematic whiteners over every contact, (L, 3m, 3m); zero rows for a contact not used
    anchor: bm.State
    W0: jnp.ndarray  # (r, q)
    c0: jnp.ndarray  # (r,)


def whitener(S: jnp.ndarray) -> jnp.ndarray:
    r"""
    Evaluates the lower-triangular inverse Cholesky whitener L^{-1} for S = L L^\top.
    Args:
        - S: symmetric positive-definite covariance matrix, shape (d, d)
    Returns:
        - W: lower-triangular whitener L^{-1}, shape (d, d)
    """
    return jsl.solve_triangular(jnp.linalg.cholesky(S), jnp.eye(S.shape[0]), lower=True)


def transition_whitener(x: bm.State, w: jnp.ndarray, dt: jnp.ndarray, v: Noise, stance: jnp.ndarray,
                        scale: jnp.ndarray | None = None) -> jnp.ndarray:
    """
    Evaluates the transition whitener chol(Q_B(x))^{-1} frozen at state x.
    Args:
        - x: start-of-interval state with m contacts
        - w: body-frame angular velocity reading in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
        - v: noise variances pytree
        - stance: boolean stance mask over the interval, shape (m,)
        - scale: optional per-contact stance slip density multiplier (defaults to ones), shape (m,)
    Returns:
        - Wf: lower-triangular transition whitener, shape (15 + 3m, 15 + 3m)
    """
    return whitener(bm.Q_body(x, w, dt, v, stance, scale))


def kinematic_whitener(JJ: jnp.ndarray, use: jnp.ndarray, v: Noise) -> jnp.ndarray:
    """
    Evaluates the stacked kinematic whitener over active contacts, zeroing rows of unused contacts.
    Args:
        - JJ: stacked Jacobian outer product J J^T, shape (3m, 3m)
        - use: boolean active-contact mask, shape (m,)
        - v: noise variances pytree
    Returns:
        - Wy: masked kinematic whitener, shape (3m, 3m)
    """
    rows = jnp.repeat(use, 3)  # (3m,)
    R = kinematic_covariance(JJ, v.sigma2_q, v.sigma2_kin)
    Rm = jnp.where(rows[:, None] & rows[None, :], R, 0.0) + jnp.diag(jnp.where(rows, 0.0, 1.0))
    return jnp.where(rows[:, None], whitener(Rm), 0.0)


def transition_residual(xj: bm.State, xj1: bm.State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray) -> jnp.ndarray:
    """
    Evaluates the unwhitened body-frame IMU and foothold transition residual between consecutive nodes.
    Args:
        - xj: start-of-interval state with m contacts
        - xj1: end-of-interval state with m contacts
        - a: body-frame specific force reading in m/s^2, shape (3,)
        - w: body-frame angular velocity reading in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
    Returns:
        - e_f: unwhitened body-frame transition residual, shape (15 + 3m,)
    """
    Rt = xj.R.T
    a_hat, w_hat = a - xj.b_a, w - xj.b_w
    e_p = Rt @ (xj1.p - xj.p - dt * xj.v - 0.5 * dt * dt * bm.G) - 0.5 * dt * dt * a_hat
    e_v = Rt @ (xj1.v - xj.v - dt * bm.G) - dt * a_hat
    e_th = lie.log(lie.exp(w_hat * dt).T @ (Rt @ xj1.R))
    e_c = (xj1.feet - xj.feet) @ xj.R
    return jnp.concatenate([e_p, e_v, e_th, e_c.reshape(-1), xj1.b_a - xj.b_a, xj1.b_w - xj.b_w])


def kinematic_residual(x: bm.State, y: jnp.ndarray) -> jnp.ndarray:
    r"""
    Evaluates unwhitened body-frame kinematic residuals y_i - R^\top (p_{c_i} - p) stacked across m contacts.
    Args:
        - x: state with m contacts
        - y: measured body-frame contact positions in m, shape (m, 3)
    Returns:
        - e_y: stacked unwhitened kinematic residual vector, shape (3m,)
    """
    return (y - (x.feet - x.p) @ x.R).reshape(-1)


def invariants(x: bm.State) -> jnp.ndarray:
    r"""
    Evaluates yaw- and position-invariant body coordinates \phi(x) = (R^\top up, R^\top v, R^\top (p_c - p), b_a, b_w).
    Args:
        - x: state with m contacts
    Returns:
        - phi: observable body-frame invariant coordinates, shape (12 + 3m,)
    """
    Rt = x.R.T
    return jnp.concatenate([Rt @ UP, Rt @ x.v, ((x.feet - x.p) @ x.R).reshape(-1), x.b_a, x.b_w])


def arrival_xi(x: bm.State, anchor: bm.State, kind: str) -> jnp.ndarray:
    r"""
    Evaluates the arrival deviation \xi(x, anchor) in standard boxminus or observability-preserving invariant form.
    Args:
        - x: oldest window state with m contacts
        - anchor: arrival linearization anchor state with m contacts
        - kind: arrival parameterization ("standard" or "invariant")
    Returns:
        - xi: arrival coordinate vector, shape (15 + 3m,) for "standard" or shape (16 + 3m,) for "invariant"
    """
    if kind == "standard":
        return bm.boxminus(x, anchor)
    hx, hy, ax, ay = x.R[0, 0], x.R[1, 0], anchor.R[0, 0], anchor.R[1, 0]
    psi = jnp.arctan2(ax * hy - ay * hx, ax * hx + ay * hy)
    return jnp.concatenate([invariants(x) - invariants(anchor), x.p - anchor.p, psi[None]])


def _node(nodes: bm.State, j: int) -> bm.State:
    return jax.tree_util.tree_map(lambda a: a[j], nodes)


def _transition(xj: bm.State, xj1: bm.State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray,
                W: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    d = bm.dim(xj.feet.shape[0])

    def f(d0: jnp.ndarray, d1: jnp.ndarray) -> jnp.ndarray:
        return W @ transition_residual(bm.boxplus(xj, d0), bm.boxplus(xj1, d1), a, w, dt)

    z = jnp.zeros(d)
    return f(z, z), jax.jacfwd(f, 0)(z, z), jax.jacfwd(f, 1)(z, z)


def _kinematic(x: bm.State, y: jnp.ndarray, W: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    def f(d0: jnp.ndarray) -> jnp.ndarray:
        return W @ kinematic_residual(bm.boxplus(x, d0), y)

    z = jnp.zeros(bm.dim(x.feet.shape[0]))
    return f(z), jax.jacfwd(f)(z)


def _arrival(win: Window, kind: str) -> tuple[jnp.ndarray, jnp.ndarray]:
    x0 = _node(win.nodes, 0)

    def f(d0: jnp.ndarray) -> jnp.ndarray:
        return win.W0 @ arrival_xi(bm.boxplus(x0, d0), win.anchor, kind) + win.c0

    z = jnp.zeros(bm.dim(x0.feet.shape[0]))
    return f(z), jax.jacfwd(f)(z)


def linearize(win: Window, kind: str) -> list[tuple[jnp.ndarray, jnp.ndarray | None, jnp.ndarray]]:
    """
    Linearizes arrival, transition, and kinematic factors across all L nodes into chain_qr block tuples.
    Args:
        - win: Bloesch Window of L nodes
        - kind: arrival parameterization ("standard" or "invariant")
    Returns:
        - blocks: L tuples (A_own shape (r_j, 15 + 3m), A_next shape (r_j, 15 + 3m) or None, e shape (r_j,))
    """
    L = win.nodes.p.shape[0]
    first = jax.tree_util.tree_map(lambda a: a[:-1], win.nodes)
    second = jax.tree_util.tree_map(lambda a: a[1:], win.nodes)
    if L > 1:
        et, J0, J1 = jax.vmap(_transition)(first, second, win.a, win.w, win.dt, win.Wf)
    ek, Jk = jax.vmap(_kinematic)(win.nodes, win.y, win.Wy)
    e0, J_arr = _arrival(win, kind)
    blocks = []
    for j in range(L):
        own, nxt, e = [Jk[j]], [jnp.zeros_like(Jk[j])], [ek[j]]
        if j == 0:
            own, nxt, e = [J_arr, *own], [jnp.zeros_like(J_arr), *nxt], [e0, *e]
        if j < L - 1:
            own, nxt, e = [*own, J0[j]], [*nxt, J1[j]], [*e, et[j]]
        blocks.append((jnp.concatenate(own), jnp.concatenate(nxt) if j < L - 1 else None, jnp.concatenate(e)))
    return blocks


def retract(win: Window, steps: jnp.ndarray) -> Window:
    """
    Retracts all L window nodes in parallel via right-SO(3) boxplus.
    Args:
        - win: Bloesch Window of L nodes with m contacts
        - steps: stacked node tangent increments, shape (L, 15 + 3m)
    Returns:
        - win_new: Window with updated nodes
    """
    return win._replace(nodes=jax.vmap(bm.boxplus)(win.nodes, steps))


def cost(win: Window, kind: str) -> jnp.ndarray:
    """
    Evaluates the nonlinear least-squares window objective 1/2 ||e||_2^2.
    Args:
        - win: Bloesch Window of L nodes
        - kind: arrival parameterization ("standard" or "invariant")
    Returns:
        - J_val: scalar least-squares cost, shape ()
    """
    return 0.5 * sum(jnp.sum(e * e) for _, _, e in linearize(win, kind))


def family(kind: str) -> Family:
    """
    Constructs the generic window.Family callbacks for Bloesch's model under arrival kind.
    Args:
        - kind: arrival parameterization ("standard" or "invariant")
    Returns:
        - fam: Family callbacks (linearize, retract, cost)
    """
    if kind not in ("standard", "invariant"):
        raise ValueError(f"arrival must be standard or invariant, got {kind!r}")
    return Family(lambda w: linearize(w, kind), retract, lambda w: cost(w, kind))


def invariant_jacobian(x: bm.State) -> jnp.ndarray:
    r"""
    Evaluates the invariant arrival coordinate Jacobian \Xi = d\xi/d\delta at x_s = anchor = x.
    Args:
        - x: anchor state with m contacts
    Returns:
        - Xi: invariant coordinate Jacobian, shape (16 + 3m, 15 + 3m)
    """
    return jax.jacfwd(lambda d: arrival_xi(bm.boxplus(x, d), x, "invariant"))(jnp.zeros(bm.dim(x.feet.shape[0])))


def in_arrival_coordinates(W: jnp.ndarray, x: bm.State, kind: str) -> jnp.ndarray:
    r"""
    Maps a tangent-space whitener W into arrival coordinates via W (standard) or W \Xi^\dagger (invariant).
    Args:
        - W: tangent-space whitener matrix, shape (15 + 3m, 15 + 3m)
        - x: arrival anchor state with m contacts
        - kind: arrival parameterization ("standard" or "invariant")
    Returns:
        - W0: arrival whitener matrix, shape (15 + 3m, 15 + 3m) or shape (15 + 3m, 16 + 3m)
    """
    if kind == "standard":
        return W
    Q, R = jnp.linalg.qr(invariant_jacobian(x), mode="reduced")
    return W @ jsl.solve_triangular(R, Q.T, lower=False)


def first_window(x0: bm.State, P0: jnp.ndarray, y: jnp.ndarray, Wy: jnp.ndarray, kind: str) -> Window:
    """
    Constructs the single-node initial Bloesch Window from prior (x0, P0) and first-sample kinematics.
    Args:
        - x0: initial prior state with m contacts
        - P0: initial prior error covariance, shape (15 + 3m, 15 + 3m)
        - y: first-sample body-frame contact positions in m, shape (m, 3)
        - Wy: first-sample masked kinematic whitener, shape (3m, 3m)
        - kind: arrival parameterization ("standard" or "invariant")
    Returns:
        - win: initial single-node Window with c0 = 0
    """
    d = bm.dim(x0.feet.shape[0])
    W0 = in_arrival_coordinates(whitener(P0), x0, kind)
    nodes = jax.tree_util.tree_map(lambda a: a[None], x0)
    return Window(nodes, jnp.zeros((0, 3)), jnp.zeros((0, 3)), jnp.zeros(0), jnp.zeros((0, d, d)), y[None],
                  Wy[None], x0, W0, jnp.zeros(W0.shape[0]))


def append(win: Window, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray, Wf: jnp.ndarray, y: jnp.ndarray,
           Wy: jnp.ndarray) -> Window:
    """
    Propagates a new terminal node from the newest state and appends its transition and kinematic whiteners.
    Args:
        - win: current Bloesch Window of L nodes with m contacts
        - a: interval specific force reading in m/s^2, shape (3,)
        - w: interval angular velocity reading in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
        - Wf: frozen transition whitener, shape (15 + 3m, 15 + 3m)
        - y: terminal sample contact positions in m, shape (m, 3)
        - Wy: terminal sample masked kinematic whitener, shape (3m, 3m)
    Returns:
        - win_ext: extended Window of L + 1 nodes
    """
    last = _node(win.nodes, -1)
    new = bm.propagate(last, a, w, dt)
    nodes = jax.tree_util.tree_map(lambda s, n: jnp.concatenate([s, n[None]]), win.nodes, new)
    return win._replace(nodes=nodes, a=jnp.concatenate([win.a, a[None]]), w=jnp.concatenate([win.w, w[None]]),
                        dt=jnp.concatenate([win.dt, dt[None]]), Wf=jnp.concatenate([win.Wf, Wf[None]]),
                        y=jnp.concatenate([win.y, y[None]]), Wy=jnp.concatenate([win.Wy, Wy[None]]))


def marginalize_oldest(win: Window, kind: str) -> tuple[Window, jnp.ndarray]:
    """
    Eliminates the oldest node via QR on its arrival, kinematic, and transition factors to form the new arrival.
    Args:
        - win: Bloesch Window with L >= 2 nodes
        - kind: arrival parameterization ("standard" or "invariant")
    Returns:
        - win_slid: reduced Window of L - 1 nodes anchored at the former second node
        - ok: boolean flag indicating oldest-node QR pivots met tolerance, shape ()
    """
    x0, x1 = _node(win.nodes, 0), _node(win.nodes, 1)
    e_a, J_a = _arrival(win, kind)
    e_t, J0, J1 = _transition(x0, x1, win.a[0], win.w[0], win.dt[0], win.Wf[0])
    e_k, J_k = _kinematic(x0, win.y[0], win.Wy[0])
    d = J0.shape[1]
    A0 = jnp.concatenate([J_a, J0, J_k])
    A1 = jnp.concatenate([jnp.zeros_like(J_a), J1, jnp.zeros_like(J_k)])
    Q, R = jnp.linalg.qr(jnp.concatenate([A0, A1], axis=1), mode="reduced")
    t = Q.T @ jnp.concatenate([e_a, e_t, e_k])
    pivots = jnp.abs(jnp.diag(R[:d, :d]))
    ok = jnp.min(pivots) > PIVOT_TOLERANCE * jnp.max(pivots)
    W0 = in_arrival_coordinates(R[d:2 * d, d:2 * d], x1, kind)
    rest = jax.tree_util.tree_map(lambda a: a[1:], win.nodes)
    return Window(rest, win.a[1:], win.w[1:], win.dt[1:], win.Wf[1:], win.y[1:], win.Wy[1:], x1, W0,
                  t[d:2 * d]), ok
