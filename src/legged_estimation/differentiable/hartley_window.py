r"""
Fixed-slot JAX moving-horizon window for Hartley's SE_{2+M}(3) x R^6 model.
Evaluates left-invariant SE_{2+M}(3) transition residuals, masked kinematic residuals, unit placeholder residuals on
inactive slots, and first-estimate arrival residuals with Jacobian anchored at W_0, plus exact working-frame
translations and QR marginalization.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legged_estimation.differentiable import hartley_model as hm
from legged_estimation.differentiable import lie
from legged_estimation.differentiable.bloesch_window import whitener
from legged_estimation.differentiable.params import Noise
from legged_estimation.differentiable.steps import kinematic_covariance
from legged_estimation.differentiable.window import Family, PIVOT_TOLERANCE


class Window(NamedTuple):
    """Hartley sliding window of L fixed-slot nodes (M slots), active/kept masks, whiteners, and anchored arrival."""

    nodes: hm.State  # stacked, leading axis L; feet (L, M, 3)
    active: jnp.ndarray  # the slots in each node's state, (L, M)
    a: jnp.ndarray  # (L - 1, 3)
    w: jnp.ndarray  # (L - 1, 3)
    dt: jnp.ndarray  # (L - 1,)
    kept: jnp.ndarray  # the contacts each transition ties, in both of its states, (L - 1, M)
    Wf: jnp.ndarray  # transitions' whiteners over the slots, zero rows for the slots not kept, (L - 1, d, d)
    y: jnp.ndarray  # contact points in B, (L, M, 3)
    Wy: jnp.ndarray  # kinematic whiteners over every slot, zero rows for a contact not measured, (L, 3M, 3M)
    anchor: hm.State
    S0: jnp.ndarray  # the coordinates of the anchor's increment the arrival holds, (d,)
    W0: jnp.ndarray  # (d, d), columns on S0 and rows padded with zeros
    c0: jnp.ndarray  # (d,)


def transition_whitener(x: hm.State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray, v: Noise,
                        kept: jnp.ndarray, scale: jnp.ndarray | None = None) -> jnp.ndarray:
    r"""
    Evaluates the slotted transition whitener combining chol(Q^L)^{-1} on base/biases and (s_i \sigma_c^2 dt)^{-1/2}.
    Args:
        - x: start-of-interval state with M contact slots
        - a: body-frame specific force reading in m/s^2, shape (3,)
        - w: body-frame angular velocity reading in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
        - v: noise variances pytree
        - kept: boolean mask of contact slots persisting across the transition, shape (M,)
        - scale: optional per-slot stance slip density multiplier (defaults to ones), shape (M,)
    Returns:
        - Wf: masked transition whitener with zero rows on unkept slots, shape (15 + 3M, 15 + 3M)
    """
    M = x.feet.shape[0]
    _, Q15 = hm.base_transition(w - x.b_w, a - x.b_a, dt, v)
    idx = hm.base_index(M)
    W = jnp.zeros((hm.dim(M), hm.dim(M))).at[jnp.ix_(idx, idx)].set(whitener(Q15))
    s = jnp.ones(M) if scale is None else scale
    feet = jnp.repeat(kept, 3) / jnp.sqrt(jnp.repeat(s, 3) * v.stance[0] * dt)  # (3M,)
    return W.at[hm.BASE:hm.BASE + 3 * M, hm.BASE:hm.BASE + 3 * M].set(jnp.diag(feet))


def kinematic_whitener(JJ: jnp.ndarray, measured: jnp.ndarray, v: Noise) -> jnp.ndarray:
    """
    Evaluates the stacked kinematic whitener over measured contact slots, zeroing rows of unmeasured slots.
    Args:
        - JJ: stacked Jacobian outer product J J^T, shape (3M, 3M)
        - measured: boolean measured-slot mask, shape (M,)
        - v: noise variances pytree
    Returns:
        - Wy: masked kinematic whitener, shape (3M, 3M)
    """
    rows = jnp.repeat(measured, 3)  # (3M,)
    R = kinematic_covariance(JJ, v.sigma2_q, v.sigma2_kin)
    Rm = jnp.where(rows[:, None] & rows[None, :], R, 0.0) + jnp.diag(jnp.where(rows, 0.0, 1.0))
    return jnp.where(rows[:, None], whitener(Rm), 0.0)


def boxminus(x: hm.State, y: hm.State) -> jnp.ndarray:
    r"""
    Evaluates the left-invariant difference x \boxminus y = (Log(X Y^{-1}), b_x - b_y) across all M slots.
    Args:
        - x: target state with M contact slots
        - y: reference state with M contact slots
    Returns:
        - xi: left-invariant tangent difference, shape (15 + 3M,)
    """
    R, T = lie.compose(x.R, hm.columns(x), *lie.inverse(y.R, hm.columns(y)))
    return jnp.concatenate([lie.sek3_log(R, T), x.b_w - y.b_w, x.b_a - y.b_a])


def transition_residual(xj: hm.State, xj1: hm.State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray) -> jnp.ndarray:
    r"""
    Evaluates the unwhitened left-invariant transition residual (Log(f_j(X_j, b_j)^{-1} X_{j+1}), b_{j+1} - b_j).
    Args:
        - xj: start-of-interval state with M contact slots
        - xj1: end-of-interval state with M contact slots
        - a: body-frame specific force reading in m/s^2, shape (3,)
        - w: body-frame angular velocity reading in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
    Returns:
        - e_f: unwhitened transition residual across all M slots, shape (15 + 3M,)
    """
    f = hm.propagate(xj, a, w, dt)
    R, T = lie.compose(*lie.inverse(f.R, hm.columns(f)), xj1.R, hm.columns(xj1))
    return jnp.concatenate([lie.sek3_log(R, T), xj1.b_w - xj.b_w, xj1.b_a - xj.b_a])


def kinematic_residual(x: hm.State, y: jnp.ndarray) -> jnp.ndarray:
    r"""
    Evaluates unwhitened body-frame kinematic residuals y_i - R^\top (p_{c_i} - p) stacked across all M slots.
    Args:
        - x: state with M contact slots
        - y: measured body-frame contact positions in m, shape (M, 3)
    Returns:
        - e_y: stacked unwhitened kinematic residual vector, shape (3M,)
    """
    return (y - (x.feet - x.p) @ x.R).reshape(-1)


def _node(nodes: hm.State, j: int) -> hm.State:
    return jax.tree_util.tree_map(lambda a: a[j], nodes)


def _transition(xj: hm.State, xj1: hm.State, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray,
                W: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    d = hm.dim(xj.feet.shape[0])

    def f(d0: jnp.ndarray, d1: jnp.ndarray) -> jnp.ndarray:
        return W @ transition_residual(hm.boxplus(xj, d0), hm.boxplus(xj1, d1), a, w, dt)

    z = jnp.zeros(d)
    return f(z, z), jax.jacfwd(f, 0)(z, z), jax.jacfwd(f, 1)(z, z)


def _kinematic(x: hm.State, y: jnp.ndarray, W: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    def f(d0: jnp.ndarray) -> jnp.ndarray:
        return W @ kinematic_residual(hm.boxplus(x, d0), y)

    z = jnp.zeros(hm.dim(x.feet.shape[0]))
    return f(z), jax.jacfwd(f)(z)


def _placeholder(active: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Constructs zero-residual identity-Jacobian rows pinning inactive contact slots to zero increment.
    Args:
        - active: boolean active-slot mask, shape (M,)
    Returns:
        - e_p: zero placeholder residual vector, shape (15 + 3M,)
        - J_p: diagonal indicator matrix on inactive coordinates, shape (15 + 3M, 15 + 3M)
    """
    off = ~hm.slot_mask(active)
    J = jnp.diag(jnp.where(off, 1.0, 0.0))
    return jnp.zeros(J.shape[0]), J


def _arrival(win: Window) -> tuple[jnp.ndarray, jnp.ndarray]:
    x0 = _node(win.nodes, 0)
    xi = boxminus(x0, win.anchor)
    return win.W0 @ jnp.where(win.S0, xi, 0.0) + win.c0, win.W0


def linearize(win: Window) -> list[tuple[jnp.ndarray, jnp.ndarray | None, jnp.ndarray]]:
    """
    Linearizes anchored arrival, placeholder, kinematic, and transition factors across all L nodes for chain_qr.
    Args:
        - win: Hartley Window of L nodes with M contact slots
    Returns:
        - blocks: L tuples (A_own shape (r_j, 15 + 3M), A_next shape (r_j, 15 + 3M) or None, e shape (r_j,), ...)
    """
    L = win.nodes.p.shape[0]
    first = jax.tree_util.tree_map(lambda a: a[:-1], win.nodes)
    second = jax.tree_util.tree_map(lambda a: a[1:], win.nodes)
    if L > 1:
        et, J0, J1 = jax.vmap(_transition)(first, second, win.a, win.w, win.dt, win.Wf)
    ek, Jk = jax.vmap(_kinematic)(win.nodes, win.y, win.Wy)
    ep, Jp = jax.vmap(_placeholder)(win.active)
    e0, J_arr = _arrival(win)
    blocks = []
    for j in range(L):
        own, nxt, e = [Jp[j], Jk[j]], [jnp.zeros_like(Jp[j]), jnp.zeros_like(Jk[j])], [ep[j], ek[j]]
        if j == 0:
            own, nxt, e = [J_arr, *own], [jnp.zeros_like(J_arr), *nxt], [e0, *e]
        if j < L - 1:
            own, nxt, e = [*own, J0[j]], [*nxt, J1[j]], [*e, et[j]]
            untouched = ~jnp.concatenate([jnp.ones(hm.BASE, dtype=bool), jnp.repeat(win.kept[j], 3),
                                          jnp.ones(6, dtype=bool)])
            blocks.append((jnp.concatenate(own), jnp.concatenate(nxt), jnp.concatenate(e), untouched))
        else:
            blocks.append((jnp.concatenate(own), None, jnp.concatenate(e)))
    return blocks


def retract(win: Window, steps: jnp.ndarray) -> Window:
    """
    Retracts all L window nodes in parallel via left-invariant SE_{2+M}(3) boxplus.
    Args:
        - win: Hartley Window of L nodes with M contact slots
        - steps: stacked left-invariant node increments, shape (L, 15 + 3M)
    Returns:
        - win_new: Window with updated nodes
    """
    return win._replace(nodes=jax.vmap(hm.boxplus)(win.nodes, steps))


def _no_cost(win: Window) -> jnp.ndarray:
    raise ValueError("Hartley's window is not a cost's: its arrival keeps the Jacobian at the anchor")


FAMILY = Family(linearize, retract, _no_cost, lambda win: jax.vmap(hm.slot_mask)(win.active))


def translate(win: Window, t: jnp.ndarray) -> Window:
    """
    Translates all window nodes and anchor by t and updates the arrival whitener via W_0 Ad_G^{-1}.
    Args:
        - win: Hartley Window of L nodes with M contact slots
        - t: spatial translation vector in m, shape (3,)
    Returns:
        - win_trans: translated Window (exact by right invariance)
    """
    M = win.nodes.feet.shape[1]
    T = jnp.eye(hm.dim(M)).at[hm.P_, hm.R_].set(lie.skew(-t))
    for j in range(M):
        T = T.at[hm.foot(j), hm.R_].set(lie.skew(-t))
    nodes = win.nodes._replace(p=win.nodes.p + t, feet=win.nodes.feet + t)
    return win._replace(nodes=nodes, anchor=hm.translate(win.anchor, t), W0=win.W0 @ jnp.where(win.S0[:, None], T, 0.0))


def marginalize_oldest(win: Window) -> tuple[Window, jnp.ndarray]:
    """
    Eliminates the oldest node via QR with decoupling unit rows on untouched next-node coordinates.
    Args:
        - win: Hartley Window with L >= 2 nodes
    Returns:
        - win_slid: reduced Window of L - 1 nodes anchored at the former second node
        - ok: boolean flag indicating oldest-node QR pivots met tolerance, shape ()
    """
    x0, x1 = _node(win.nodes, 0), _node(win.nodes, 1)
    e_a, J_a = _arrival(win)
    e_t, J0, J1 = _transition(x0, x1, win.a[0], win.w[0], win.dt[0], win.Wf[0])
    e_k, J_k = _kinematic(x0, win.y[0], win.Wy[0])
    e_p, J_p = _placeholder(win.active[0])
    d = J0.shape[1]
    keep = jnp.concatenate([jnp.ones(hm.BASE, dtype=bool), jnp.repeat(win.kept[0], 3), jnp.ones(6, dtype=bool)])
    unit = jnp.diag(jnp.where(keep, 0.0, 1.0))
    A0 = jnp.concatenate([J_a, J_p, J0, J_k, jnp.zeros_like(unit)])
    A1 = jnp.concatenate([jnp.zeros_like(J_a), jnp.zeros_like(J_p), J1, jnp.zeros_like(J_k), unit])
    Q, R = jnp.linalg.qr(jnp.concatenate([A0, A1], axis=1), mode="reduced")
    t = Q.T @ jnp.concatenate([e_a, e_p, e_t, e_k, jnp.zeros(d)])
    pivots = jnp.abs(jnp.diag(R[:d, :d]))
    ok = jnp.min(pivots) > PIVOT_TOLERANCE * jnp.max(pivots)
    W0 = jnp.where(keep[:, None], R[d:2 * d, d:], 0.0)
    c0 = jnp.where(keep, t[d:2 * d], 0.0)
    rest = jax.tree_util.tree_map(lambda a: a[1:], win.nodes)
    return Window(rest, win.active[1:], win.a[1:], win.w[1:], win.dt[1:], win.kept[1:], win.Wf[1:], win.y[1:],
                  win.Wy[1:], x1, keep, W0, c0), ok


def newest_block(P: jnp.ndarray, active: jnp.ndarray) -> jnp.ndarray:
    """
    Zeros rows and columns of inactive contact slots in a terminal marginal covariance matrix.
    Args:
        - P: full-slot marginal covariance, shape (15 + 3M, 15 + 3M)
        - active: boolean active-slot mask at the terminal node, shape (M,)
    Returns:
        - P_active: covariance zeroed on inactive slots, shape (15 + 3M, 15 + 3M)
    """
    keep = hm.slot_mask(active)
    return jnp.where(keep[:, None] & keep[None, :], P, 0.0)
