r"""
The plain EKF of Bloesch's model, F at the posterior and H at the prior: the prediction one marginalization of a window
gives, and the update one Gauss-Newton step of a window of one state gives, with the prior as its arrival. The
observability-constrained EKF evaluates F and H elsewhere and equals no window step, so the N = 0 identity of the window
is checked against these.
"""

from __future__ import annotations

import numpy as np

from legged_estimation.inference.kalman import gain, joseph, predict_covariance
from legged_estimation.models.bloesch.measurement import H_matrix, h
from legged_estimation.models.bloesch.process import F_matrix, Q_world, foot_densities, propagate
from legged_estimation.models.bloesch.state import State, boxplus
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, Sample, SlipNoise, kinematic_covariance


def standard_update(x: State, P: np.ndarray, sample: Sample, kinematics: KinematicNoise) -> tuple[State, np.ndarray]:
    """
    Computes the unconstrained Bloesch EKF measurement update using H evaluated at the prior x.
    Args:
        - x: prior Bloesch state
        - P: prior error covariance, shape (15 + 3 * m, 15 + 3 * m)
        - sample: kinematic measurement sample
        - kinematics: kinematic noise parameters
    Returns:
        - x_post: posterior Bloesch state
        - P_post: Joseph-form posterior covariance, shape (15 + 3 * m, 15 + 3 * m)
    """
    legs = np.flatnonzero(sample.kin_use)
    if len(legs) == 0:
        return x, P
    H = H_matrix(x, legs)
    nu = (sample.y - h(x))[legs].ravel()
    R = kinematic_covariance(sample.J[legs], kinematics)
    K, _ = gain(P, H, R)
    return boxplus(x, K @ nu), joseph(P, K, H, R)


def standard_predict(x: State, P: np.ndarray, interval: Interval, imu: ImuNoise,
                     slip: SlipNoise) -> tuple[State, np.ndarray]:
    """
    Computes the unconstrained Bloesch EKF propagation step using F evaluated at the posterior x.
    Args:
        - x: posterior Bloesch state at interval start
        - P: posterior error covariance at interval start, shape (15 + 3 * m, 15 + 3 * m)
        - interval: IMU and stance interval inputs
        - imu: IMU noise densities
        - slip: contact slip noise densities
    Returns:
        - x_next: propagated prior state at interval end
        - P_next: propagated prior covariance, shape (15 + 3 * m, 15 + 3 * m)
    """
    Q = Q_world(x, interval.w, interval.dt, imu, foot_densities(interval.stance, slip))
    F = F_matrix(x, interval.a, interval.w, interval.dt)
    return propagate(x, interval.a, interval.w, interval.dt), predict_covariance(P, F, Q)
