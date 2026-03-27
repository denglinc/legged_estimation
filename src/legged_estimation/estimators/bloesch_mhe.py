"""
Contact-aided moving-horizon estimator on Bloesch's model with an observability-preserving arrival prior.
Marginalizing oldest states propagates no information onto world position or yaw, matching the unobservable subspace
of the observability-constrained EKF.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.estimators.moving_horizon import MovingHorizon, WindowSettings
from legged_estimation.inference.protocol import WindowSolver
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, Sample, SlipNoise
from legged_estimation.problems.bloesch import window as bw


@dataclass(frozen=True)
class BloeschFamily:
    """Bloesch-model window construction and world-frame identity hooks for MovingHorizon."""

    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise

    def prior_in_working_frame(self, x0: bs.State, P0: np.ndarray) -> tuple[bs.State, np.ndarray, np.ndarray]:
        """
        Validates P0 shape and returns the prior directly in world coordinates (the working frame).
        Args:
            - x0: initial prior state with m contacts
            - P0: initial prior error covariance, shape (15 + 3m, 15 + 3m)
        Returns:
            - x0: initial prior state in world frame
            - P0: initial prior error covariance, shape (15 + 3m, 15 + 3m)
            - origin: zero working-frame origin in m, shape (3,)
        """
        if np.shape(P0) != (bs.dim(x0.m),) * 2:
            raise ValueError(f"P0 has shape {np.shape(P0)}, the state {bs.dim(x0.m)} coordinates")
        return x0, P0, np.zeros(3)

    def first_window(self, x0: bs.State, P0: np.ndarray) -> bw.BloeschWindow:
        """
        Constructs the initial single-node BloeschWindow with the prior as its arrival cost.
        Args:
            - x0: initial prior state with m contacts
            - P0: initial prior error covariance, shape (15 + 3m, 15 + 3m)
        Returns:
            - window: initial BloeschWindow before first-sample kinematics
        """
        return bw.first_window(x0, P0)

    def first_sample(self, window: bw.BloeschWindow, sample: Sample) -> bw.BloeschWindow:
        return bw.measure(window, sample, self.kinematics)

    def add_interval(self, window: bw.BloeschWindow, interval: Interval, sample: Sample) -> bw.BloeschWindow:
        return bw.measure(bw.append(window, interval, self.imu, self.slip), sample, self.kinematics)

    def working_frame(self, window: bw.BloeschWindow, origin: np.ndarray) -> tuple[bw.BloeschWindow, np.ndarray]:
        """
        Leaves the window and world origin unchanged because Bloesch Jacobians carry no origin lever arm.
        Args:
            - window: current BloeschWindow
            - origin: zero world origin in m, shape (3,)
        Returns:
            - window: unchanged BloeschWindow
            - origin: unchanged zero origin in m, shape (3,)
        """
        return window, origin

    def world(self, x: bs.State, P: np.ndarray, origin: np.ndarray) -> tuple[bs.State, np.ndarray]:
        """
        Identity working-to-world map for Bloesch states and error covariances.
        Args:
            - x: state in world frame
            - P: error covariance in world frame, shape (15 + 3m, 15 + 3m)
            - origin: zero world origin in m, shape (3,)
        Returns:
            - x: state in world frame
            - P: error covariance in world frame, shape (15 + 3m, 15 + 3m)
        """
        return x, P


def bloesch_mhe(settings: WindowSettings, imu: ImuNoise, slip: SlipNoise, kinematics: KinematicNoise,
                solver: WindowSolver, options: object) -> MovingHorizon:
    """
    Constructs a MovingHorizon estimator configured for Bloesch's model.
    Args:
        - settings: sliding-window horizon configuration
        - imu: IMU noise densities
        - slip: stance and swing foot slip noise densities
        - kinematics: joint and foot kinematic noise parameters
        - solver: window optimization backend
        - options: backend-specific solver options
    Returns:
        - estimator: configured Bloesch MovingHorizon estimator
    """
    return MovingHorizon(settings, BloeschFamily(imu, slip, kinematics), solver, options)
