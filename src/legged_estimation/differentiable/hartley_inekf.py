r"""
Differentiable JAX scan twin of Hartley's right-invariant EKF on fixed-slot SE_{2+M}(3) x R^6 states.
Propagates in relative working-frame coordinates P_{k+1}^- = \Phi^r P_k^+ \Phi^{r\top} + D Q_k D^\top, applies
masked left-invariant Joseph updates, decouples removed slots, initializes newly added slots at p^+ + R^+ y_i, and
recentres the working frame beyond radius.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legged_estimation.differentiable import hartley_model as hm
from legged_estimation.differentiable import kalman, lie
from legged_estimation.differentiable.params import Noise, noise
from legged_estimation.differentiable.steps import Steps, kinematic_covariance


class Carry(NamedTuple):
    """Scan carry holding working-frame slotted state, relative covariance, and working-frame world origin."""

    x: hm.State
    Pr: jnp.ndarray  # covariance in the relative coordinates, working frame, (15 + 3M, 15 + 3M)
    origin: jnp.ndarray  # the working frame's world origin, (3,)


class Output(NamedTuple):
    """Per-step working-frame slotted state, relative covariance, world origin, and SPD innovation flag."""

    x: hm.State
    Pr: jnp.ndarray
    origin: jnp.ndarray
    ok: jnp.ndarray  # the innovation covariance was positive definite (or nothing was corrected)


def recentre(c: Carry, radius: float) -> Carry:
    """
    Shifts the working frame to the base whenever ||c.x.p|| > radius via exact invariant translation.
    Args:
        - c: filter carry in working frame
        - radius: recentring threshold in m
    Returns:
        - c_rec: recentred filter carry
    """
    far = c.x.p @ c.x.p > radius**2
    t = -c.x.p
    T = jnp.eye(c.Pr.shape[0]).at[hm.P_, hm.R_].set(lie.skew(t))
    Pr = T @ c.Pr @ T.T
    Pr = 0.5 * (Pr + Pr.T)
    moved = Carry(hm.translate(c.x, t), Pr, c.origin - t)
    return jax.tree_util.tree_map(lambda a, b: jnp.where(far, a, b), moved, c)


def predict(c: Carry, a: jnp.ndarray, w: jnp.ndarray, dt: jnp.ndarray, v: Noise, active: jnp.ndarray,
            scale: jnp.ndarray) -> Carry:
    """
    Propagates the working-frame mean and relative-coordinate covariance across one IMU interval.
    Args:
        - c: posterior filter carry at step k
        - a: body-frame specific force reading in m/s^2, shape (3,)
        - w: body-frame angular velocity reading in rad/s, shape (3,)
        - dt: interval duration in s, shape ()
        - v: noise variances pytree
        - active: boolean mask of slots active over the interval, shape (M,)
        - scale: per-slot stance slip density multiplier, shape (M,)
    Returns:
        - c_prior: predicted carry at step k + 1
    """
    x_next = hm.propagate(c.x, a, w, dt)
    Phi, Q = hm.world_transition(c.x, x_next, a, w, dt, v, active, scale)
    Phi = hm.relative_transition(Phi, active)
    return Carry(x_next, kalman.predict_covariance(c.Pr, Phi, hm.to_relative(Q, active)), c.origin)


def correct(c: Carry, y: jnp.ndarray, JJ: jnp.ndarray, legs: jnp.ndarray, active: jnp.ndarray,
            v: Noise) -> tuple[Carry, jnp.ndarray]:
    """
    Applies a masked left-invariant Joseph update in relative coordinates for corrected contact slots.
    Args:
        - c: predicted filter carry
        - y: measured body-frame contact positions in m, shape (M, 3)
        - JJ: stacked Jacobian outer product J J^T, shape (3M, 3M)
        - legs: boolean mask of slots corrected at this sample, shape (M,)
        - active: boolean mask of slots active prior to removal/addition, shape (M,)
        - v: noise variances pytree
    Returns:
        - c_corr: corrected filter carry
        - ok: boolean flag indicating innovation covariance was positive definite, shape ()
    """
    x = c.x
    M = x.feet.shape[0]
    any_used = jnp.any(legs)
    R = x.R
    z = (y @ R.T - (x.feet - x.p)).reshape(-1)  # (3M,)
    H = jnp.zeros((3 * M, hm.dim(M)))
    for j in range(M):
        H = H.at[3 * j:3 * j + 3, hm.foot(j)].set(jnp.eye(3))
    RR = jnp.kron(jnp.eye(M), R)  # (3M, 3M)
    N = RR @ kinematic_covariance(JJ, v.sigma2_q, v.sigma2_kin) @ RR.T
    H, z, N = kalman.masked(H, z, N, jnp.repeat(legs, 3))
    K, _, ok = kalman.gain(c.Pr, H, N)
    dz = K @ z
    dx = dz
    for j in range(M):
        dx = dx.at[hm.foot(j)].add(jnp.where(active[j], dz[hm.P_], 0.0))
    x_new = hm.boxplus(x, dx)
    Pr = kalman.joseph(c.Pr, K, H, N)
    x_new = jax.tree_util.tree_map(lambda a, b: jnp.where(any_used, a, b), x_new, x)
    Pr = jnp.where(any_used, Pr, c.Pr)
    return Carry(x_new, Pr, c.origin), ok | ~any_used


def remove_and_add(c: Carry, y: jnp.ndarray, JJ: jnp.ndarray, remove: jnp.ndarray, add: jnp.ndarray,
                   in_state: jnp.ndarray, v: Noise) -> Carry:
    """
    Decouples removed contact slots and initializes newly added slots at p + R y_i with block R R_i R^T.
    Args:
        - c: corrected filter carry
        - y: measured body-frame contact positions in m, shape (M, 3)
        - JJ: stacked Jacobian outer product J J^T, shape (3M, 3M)
        - remove: boolean mask of slots lifted off at this sample, shape (M,)
        - add: boolean mask of slots touched down at this sample, shape (M,)
        - in_state: boolean mask of slots active after removal and addition, shape (M,)
        - v: noise variances pytree
    Returns:
        - c_post: carry after contact removal and augmentation
    """
    x = c.x
    M = x.feet.shape[0]
    R_y = kinematic_covariance(JJ, v.sigma2_q, v.sigma2_kin)  # (3M, 3M)
    Pr = c.Pr
    feet = x.feet
    for i in range(M):
        block = x.R @ R_y[3 * i:3 * i + 3, 3 * i:3 * i + 3] @ x.R.T
        rows = hm.foot(i)
        added = Pr.at[rows, :].set(0.0).at[:, rows].set(0.0).at[rows, rows].set(block)
        Pr = jnp.where(add[i], added, Pr)
        feet = feet.at[i].set(jnp.where(add[i], x.p + x.R @ y[i], feet[i]))
    gone = remove | ~in_state
    Pr = jnp.where(jnp.any(gone), hm.decouple(Pr, ~gone), Pr)
    feet = jnp.where(in_state[:, None], feet, x.p)
    return Carry(hm.State(x.R, x.v, x.p, feet, x.b_w, x.b_a), Pr, c.origin)


def start(x0: hm.State, P0: jnp.ndarray, slots: int, radius: float, log_s0: jnp.ndarray | float = 0.0) -> Carry:
    """
    Initializes the working-frame Carry from a base-and-bias prior with all M contact slots inactive.
    Args:
        - x0: initial slotted prior state with all M slots inactive
        - P0: initial right-invariant prior covariance on (R, v, p, b_w, b_a), shape (15, 15)
        - slots: total robot contact slots M
        - radius: working-frame recentring threshold in m
        - log_s0: log scale factor applied to P0, scalar or shape ()
    Returns:
        - carry0: initial recentred filter Carry
    """
    idx = hm.base_index(slots)
    Pr = jnp.eye(hm.dim(slots)).at[jnp.ix_(idx, idx)].set(jnp.exp(log_s0) * P0)  # (15 + 3M, 15 + 3M)
    return recentre(Carry(x0, Pr, jnp.zeros(3)), radius)


def run(theta: jnp.ndarray, steps: Steps, x0: hm.State, P0: jnp.ndarray, radius: float,
        log_s0: jnp.ndarray | float = 0.0, checkpoint: bool = False) -> Output:
    """
    Scans Hartley's right-invariant EKF across an entire n-step trajectory.
    Args:
        - theta: Hartley log-variance vector, shape (11,)
        - steps: fixed-shape trajectory inputs of length n (index 0 has no interval)
        - x0: initial M-slot prior state with all slots inactive
        - P0: initial prior covariance on (R, v, p, b_w, b_a), shape (15, 15)
        - radius: working-frame recentring threshold in m
        - log_s0: log multiplier on P0, scalar or shape ()
        - checkpoint: whether to wrap scan body in jax.checkpoint for reverse-mode memory reduction
    Returns:
        - out: Output pytree with leading axis n (Pr of shape (n, 15 + 3M, 15 + 3M), origin (n, 3), ok (n,))
    """
    v = noise("hartley", theta)
    M = steps.y.shape[1]
    prev = jnp.concatenate([jnp.zeros((1, M), dtype=bool), steps.in_state[:-1]])  # (n, M)

    def body(c: Carry, s: tuple, interval: bool) -> tuple[Carry, Output]:
        a, w, dt, y, JJ, correct_k, remove_k, add_k, in_state_k, prev_k, scale = s
        if interval:  # one of zero length (a pool's padding, differentiable/takes.py) moves nothing
            moved = dt > 0.0
            c = jax.tree_util.tree_map(lambda new, old: jnp.where(moved, new, old),
                                       predict(c, a, w, jnp.where(moved, dt, 1e-3), v, prev_k, scale), c)
        c, ok = correct(c, y, JJ, correct_k, prev_k, v)
        c = remove_and_add(c, y, JJ, remove_k, add_k, in_state_k, v)
        c = Carry(c.x, 0.5 * (c.Pr + c.Pr.T), c.origin)
        c = recentre(c, radius)
        return c, Output(c.x, c.Pr, c.origin, ok)

    seq = (steps.a, steps.w, steps.dt, steps.y, steps.JJ, steps.correct, steps.remove, steps.add, steps.in_state,
           prev, steps.slip_scale)
    c = start(x0, P0, M, radius, log_s0)
    c, first = body(c, jax.tree_util.tree_map(lambda s: s[0], seq), False)
    def interval(cc: Carry, s: tuple) -> tuple[Carry, Output]:
        return body(cc, s, True)

    _, out = jax.lax.scan(jax.checkpoint(interval) if checkpoint else interval, c,
                          jax.tree_util.tree_map(lambda s: s[1:], seq))
    return jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a[None], b]), first, out)
