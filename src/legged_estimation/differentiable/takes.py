"""
Batched multi-run filter evaluation via jax.vmap over padded equal-length trajectories.
Pads shorter runs with zero-duration no-op steps (dt = 0, no active measurements or contact transitions) so state
means and covariances stay bitwise constant across padded tails, then concatenates per-run residuals on unpadded rows.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp

from legged_estimation.differentiable import bloesch_ekf as jbekf
from legged_estimation.differentiable import hartley_inekf as jinekf
from legged_estimation.differentiable import loss as jl
from legged_estimation.differentiable.steps import Steps


def pad(steps: Steps, n: int) -> Steps:
    """
    Pads a Steps trajectory of length k <= n to length n with zero-duration no-op tail steps.
    Args:
        - steps: unpadded run inputs spanning k steps
        - n: target padded step count (n >= k)
    Returns:
        - padded: Steps pytree padded to length n along the leading axis
    """
    k = steps.dt.shape[0]
    if n < k:
        raise ValueError(f"a run of {k} steps cannot be padded to {n}")

    def tail(x: jnp.ndarray, value: jnp.ndarray) -> jnp.ndarray:
        return jnp.concatenate([x, jnp.broadcast_to(value, (n - k, *x.shape[1:])).astype(x.dtype)])

    none = jnp.zeros(steps.stance.shape[1], dtype=bool)
    return Steps(a=tail(steps.a, 0.0), w=tail(steps.w, 0.0), dt=tail(steps.dt, 0.0), stance=tail(steps.stance, none),
                 y=tail(steps.y, steps.y[-1]), JJ=tail(steps.JJ, steps.JJ[-1]), kin_use=tail(steps.kin_use, none),
                 correct=tail(steps.correct, none), remove=tail(steps.remove, none), add=tail(steps.add, none),
                 in_state=tail(steps.in_state, steps.in_state[-1]), slip_scale=tail(steps.slip_scale, 1.0))


class Pool(NamedTuple):
    """Batch of T runs padded to max length n and stacked along a leading batch axis together with priors."""

    steps: Steps  # every field (T, n, ...)
    x0: object  # the priors' states, every field (T, ...)
    P0: jnp.ndarray  # their covariances, (T, d, d)
    lengths: tuple[int, ...]  # each run's own steps


def stack(runs: Sequence[tuple[Steps, object, jnp.ndarray]]) -> Pool:
    """
    Pads T runs to the maximum run length n and stacks steps, initial states, and initial covariances.
    Args:
        - runs: sequence of T tuples (steps, x0, P0) with P0 of shape (d, d)
    Returns:
        - pool: batched Pool pytree with leading batch dimension T
    """
    lengths = tuple(int(s.dt.shape[0]) for s, _, _ in runs)
    n = max(lengths)
    padded = [pad(s, n) for s, _, _ in runs]
    steps = jax.tree_util.tree_map(lambda *x: jnp.stack(x), *padded)
    x0 = jax.tree_util.tree_map(lambda *x: jnp.stack([jnp.asarray(v) for v in x]), *[x for _, x, _ in runs])
    return Pool(steps, x0, jnp.stack([jnp.asarray(P) for _, _, P in runs]), lengths)


def run(family: str, theta: jnp.ndarray, pool: Pool, radius: float | None = None,
        log_s0: jnp.ndarray | float = 0.0) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Evaluates the JAX filter twin in parallel across all T runs in pool via jax.vmap.
    Args:
        - family: model family ("hartley" or "bloesch")
        - theta: log-variance vector, shape (11,) for Hartley or shape (16,) for Bloesch
        - pool: batched Pool of T padded trajectories of length n
        - radius: working-frame recentring radius in m (required for "hartley")
        - log_s0: log scale factor applied to initial prior covariances, scalar or shape ()
    Returns:
        - v: posterior world velocities across all runs including padded tails, shape (T, n, 3)
        - R: posterior attitudes R_WB across all runs including padded tails, shape (T, n, 3, 3)
    """
    if family not in ("hartley", "bloesch"):
        raise ValueError(f"unknown family {family!r}")
    if family == "hartley" and radius is None:
        raise ValueError("hartley requires a recentring radius")

    def one(steps: Steps, x0: object, P0: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        out = jinekf.run(theta, steps, x0, P0, radius, log_s0, True) if family == "hartley" else \
            jbekf.run(theta, steps, x0, P0, log_s0)
        return out.x.v, out.x.R

    return jax.vmap(one)(pool.steps, pool.x0, pool.P0)  # (T, n, 3), (T, n, 3, 3)


def residuals(v: jnp.ndarray, R: jnp.ndarray, truths: Sequence[jl.Truth], rows: Sequence[jl.Rows],
              lengths: Sequence[int], dt: float, sigma_v: float, sigma_t: float,
              weights: Sequence[float] | None = None) -> jnp.ndarray:
    """
    Concatenates optionally weighted velocity and tilt residuals across each run's unpadded length.
    Args:
        - v: batched posterior world velocities, shape (T, n, 3)
        - R: batched posterior attitudes R_WB, shape (T, n, 3, 3)
        - truths: per-run ground-truth trajectories of length T
        - rows: per-run scored index sets of length T
        - lengths: unpadded step counts for each of the T runs
        - dt: sample period in s
        - sigma_v: velocity normalization standard deviation in m/s
        - sigma_t: tilt normalization standard deviation in rad
        - weights: optional per-run residual multipliers of length T (defaults to 1.0)
    Returns:
        - r: stacked normalized residual vector across all T runs, shape (n_res,)
    """
    weights = [1.0] * len(lengths) if weights is None else weights
    return jnp.concatenate([w * jl.residuals(v[i, :n], R[i, :n], truth, r, dt, sigma_v, sigma_t)
                            for i, (truth, r, n, w) in enumerate(zip(truths, rows, lengths, weights, strict=True))])
