r"""
Log-variance noise parameterizations \theta_i = \log \sigma_i^2 for Hartley (11 parameters, isotropic stance slip)
and Bloesch (16 parameters, body-diagonal stance and swing slip), mapping between log-variance vectors and model
noise structures.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legged_estimation.models.sensors import ImuNoise, KinematicNoise, SlipNoise

NAMES = {
    "hartley": ("sigma2_w", "sigma2_a_x", "sigma2_a_y", "sigma2_a_z", "sigma2_bw", "sigma2_ba", "slip", "sigma2_q",
                "sigma2_kin_x", "sigma2_kin_y", "sigma2_kin_z"),
    "bloesch": ("sigma2_w", "sigma2_a_x", "sigma2_a_y", "sigma2_a_z", "sigma2_bw", "sigma2_ba", "stance_x",
                "stance_y", "stance_z", "swing_x", "swing_y", "swing_z", "sigma2_q", "sigma2_kin_x", "sigma2_kin_y",
                "sigma2_kin_z"),
}


class Noise(NamedTuple):
    """Process and kinematic measurement noise variances/densities stored as a JAX pytree."""

    sigma2_w: jnp.ndarray  # gyro density, rad^2/s
    sigma2_a: jnp.ndarray  # accelerometer density, body diagonal, m^2/s^3, shape (3,)
    sigma2_bw: jnp.ndarray  # gyro bias random walk, rad^2/s^3
    sigma2_ba: jnp.ndarray  # accelerometer bias random walk, m^2/s^5
    stance: jnp.ndarray  # slip density in stance, body diagonal, m^2/s, shape (3,)
    swing: jnp.ndarray  # slip density in swing, body diagonal, m^2/s, shape (3,); Bloesch only
    sigma2_q: jnp.ndarray  # encoder variance per joint, rad^2
    sigma2_kin: jnp.ndarray  # kinematic-model variance, body diagonal, m^2, shape (3,)


def theta_from_noise(family: str, imu: ImuNoise, slip: SlipNoise, kinematics: KinematicNoise) -> np.ndarray:
    r"""
    Packs IMU, slip, and kinematic noise parameters into a log-variance vector \theta.
    Args:
        - family: model family ("bloesch" or "hartley")
        - imu: IMU noise densities
        - slip: stance and swing slip densities (isotropic stance required for "hartley")
        - kinematics: joint encoder and foot kinematic variances
    Returns:
        - theta: log-variance parameter vector, shape (16,) for Bloesch or shape (11,) for Hartley
    """
    head = [imu.sigma2_w, *imu.sigma2_a, imu.sigma2_bw, imu.sigma2_ba]
    tail = [kinematics.sigma2_q, *kinematics.sigma2_kin]
    if family == "hartley":
        middle = [slip.isotropic_stance()]
    elif family == "bloesch":
        middle = [*slip.stance, *slip.swing]
    else:
        raise ValueError(f"unknown family {family!r}")
    return np.log(np.array(head + middle + tail, dtype=float))


def noise(family: str, theta: jnp.ndarray, swing: jnp.ndarray | None = None) -> Noise:
    r"""
    Exponentiates log-variances \theta = \log \sigma^2 into a traced JAX Noise pytree.
    Args:
        - family: model family ("bloesch" or "hartley")
        - theta: log-variance vector, shape (16,) for Bloesch or shape (11,) for Hartley
        - swing: placeholder swing slip density for Hartley (defaults to ones), shape (3,)
    Returns:
        - noise_tree: JAX Noise pytree of variances and densities
    """
    v = jnp.exp(jnp.asarray(theta))
    if family == "hartley":
        if v.shape != (11,):
            raise ValueError(f"hartley's theta has 11 entries, got shape {v.shape}")
        return Noise(v[0], v[1:4], v[4], v[5], jnp.full(3, v[6]), jnp.ones(3) if swing is None else swing, v[7],
                     v[8:11])
    if family == "bloesch":
        if v.shape != (16,):
            raise ValueError(f"bloesch's theta has 16 entries, got shape {v.shape}")
        return Noise(v[0], v[1:4], v[4], v[5], v[6:9], v[9:12], v[12], v[13:16])
    raise ValueError(f"unknown family {family!r}")


def noise_values(family: str, theta: np.ndarray, slip: SlipNoise) -> tuple[ImuNoise, SlipNoise, KinematicNoise]:
    """
    Converts a log-variance vector back into NumPy noise dataclasses for reference estimators.
    Args:
        - family: model family ("bloesch" or "hartley")
        - theta: log-variance vector, shape (16,) for Bloesch or shape (11,) for Hartley
        - slip: reference SlipNoise supplying the uncalibrated swing density for Hartley
    Returns:
        - imu: IMU noise densities
        - slip_out: stance and swing foot slip densities
        - kinematics: joint encoder and foot kinematic variances
    """
    v = np.exp(np.asarray(theta, dtype=float))
    imu = ImuNoise(v[1:4], float(v[0]), float(v[5]), float(v[4]))
    if family == "hartley":
        return imu, SlipNoise(np.full(3, v[6]), slip.swing), KinematicNoise(float(v[7]), v[8:11])
    if family == "bloesch":
        return imu, SlipNoise(v[6:9], v[9:12]), KinematicNoise(float(v[12]), v[13:16])
    raise ValueError(f"unknown family {family!r}")
