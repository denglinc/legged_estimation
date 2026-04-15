r"""
Fixed-shape JAX input arrays for scan-based trajectory evaluation, precomputing discrete contact masks, stale-joint
gating, Hartley contact lifecycle flags, and outer products JJ_j = J_k J_k^\top prior to tracing.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legged_estimation.models.sensors import Inputs, contact_events


class Steps(NamedTuple):
    """Fixed-shape run input arrays; index 0 holds initial measurements with placeholder interval fields."""

    a: jnp.ndarray  # specific force held over the interval ending at the step, B, (n, 3)
    w: jnp.ndarray  # angular rate, B, (n, 3)
    dt: jnp.ndarray  # interval length, s, (n,)
    stance: jnp.ndarray  # stance flags of the interval (AND rule), (n, m)
    y: jnp.ndarray  # contact points in B, (n, m, 3)
    JJ: jnp.ndarray  # J J^T of the stacked kinematic Jacobians, (n, 3m, 3m)
    kin_use: jnp.ndarray  # Bloesch: measurements to use, (n, m)
    correct: jnp.ndarray  # Hartley: corrected feet, (n, m)
    remove: jnp.ndarray  # Hartley: removed feet, (n, m)
    add: jnp.ndarray  # Hartley: added feet, (n, m)
    in_state: jnp.ndarray  # Hartley: feet in the state after the step, (n, m)
    slip_scale: jnp.ndarray  # each contact's scale of the stance density over the interval, 1 without one, (n, m)


def from_inputs(inputs: Inputs, start: int = 0, stop: int | None = None) -> Steps:
    """
    Slices a contiguous segment [start, stop) of sensor Inputs into fixed-shape JAX Steps arrays.
    Args:
        - inputs: full log sensor inputs with optional slip_scale
        - start: index of initial sample (carrying no leading interval)
        - stop: exclusive end sample index (defaults to inputs.steps)
    Returns:
        - steps: fixed-shape JAX pytree spanning n = stop - start samples
    """
    stop = inputs.steps if stop is None else stop
    if not 0 <= start < stop <= inputs.steps:
        raise ValueError(f"steps [{start}, {stop}) outside the log's {inputs.steps}")
    n, m = stop - start, inputs.y.shape[1]
    a, w = np.zeros((n, 3)), np.zeros((n, 3))
    dt = np.full(n, float(inputs.dt))
    stance = np.zeros((n, m), dtype=bool)
    a[1:], w[1:], stance[1:] = inputs.a[start:stop - 1], inputs.w[start:stop - 1], inputs.stance[start:stop - 1]
    scale = np.ones((n, m))
    if inputs.slip_scale is not None:
        scale[1:] = inputs.slip_scale[start:stop - 1]
    J = inputs.J[start:stop].reshape(n, 3 * m, -1)  # (n, 3m, n_q)
    events = contact_events(inputs.contact, inputs.joint_stale, start)
    return Steps(a=jnp.asarray(a), w=jnp.asarray(w), dt=jnp.asarray(dt), stance=jnp.asarray(stance),
                 y=jnp.asarray(inputs.y[start:stop]), JJ=jnp.asarray(J @ J.transpose(0, 2, 1)),  # (n, 3m, 3m)
                 kin_use=jnp.asarray(inputs.kin_use[start:stop]), correct=jnp.asarray(events.correct[start:stop]),
                 remove=jnp.asarray(events.remove[start:stop]), add=jnp.asarray(events.add[start:stop]),
                 in_state=jnp.asarray(events.in_state[start:stop]), slip_scale=jnp.asarray(scale))


def kinematic_covariance(JJ: jnp.ndarray, sigma2_q: jnp.ndarray, sigma2_kin: jnp.ndarray) -> jnp.ndarray:
    r"""
    Evaluates the stacked body-frame kinematic covariance R_y = \sigma_q^2 J J^\top + I_m \otimes diag(\sigma_{kin}^2).
    Args:
        - JJ: stacked Jacobian outer product J J^\top, shape (3m, 3m)
        - sigma2_q: joint encoder variance in rad^2, shape ()
        - sigma2_kin: body-diagonal kinematic model variance in m^2, shape (3,)
    Returns:
        - R_y: stacked kinematic measurement covariance in m^2, shape (3m, 3m)
    """
    m = JJ.shape[0] // 3
    return sigma2_q * JJ + jnp.kron(jnp.eye(m), jnp.diag(sigma2_kin))
