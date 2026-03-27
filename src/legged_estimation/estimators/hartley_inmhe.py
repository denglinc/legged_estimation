"""
Invariant moving-horizon estimator on Hartley's SE_{2+m}(3) x R^6 model.
Maintains the sliding window in a working frame kept within recentre_radius_m of the newest base so left-increment
transition and arrival Jacobians stay bounded, with arrival linearization anchored at first estimates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.estimators.moving_horizon import MovingHorizon, WindowSettings
from legged_estimation.inference.protocol import WindowSolver
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, Sample, SlipNoise, contact_step
from legged_estimation.problems.hartley import window as hw


def check_contact_flags(sample: Sample) -> None:
    """
    Validates that sample.contact has the same contact count as sample.y.
    Args:
        - sample: kinematic measurement sample
    Raises:
        - ValueError: if len(sample.contact) != len(sample.y)
    """
    if len(sample.contact) != len(sample.y):
        raise ValueError(f"the contact flags name {len(sample.contact)} contacts, the sample holds {len(sample.y)}")


@dataclass
class HartleyFamily:
    """Hartley-model window construction, contact lifecycle updates, and working-frame translations."""

    kinematic_linearization: str
    recentre_radius_m: float
    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise

    def __post_init__(self) -> None:
        if not self.recentre_radius_m > 0.0:
            raise ValueError(f"recentre_radius_m must be positive, got {self.recentre_radius_m}")
        self.slip.isotropic_stance()

    def prior_in_working_frame(self, x0: hs.State, P0: np.ndarray) -> tuple[hs.State, np.ndarray, np.ndarray]:
        """
        Recentres the initial prior into the working frame if ||x0.p|| > recentre_radius_m.
        Args:
            - x0: initial prior state in world frame
            - P0: initial left-invariant error covariance, shape (15 + 3m, 15 + 3m)
        Returns:
            - x0_work: initial prior state in working frame
            - P0_work: initial left-invariant error covariance in working frame, shape (15 + 3m, 15 + 3m)
            - origin: working-frame origin in world coordinates in m, shape (3,)
        """
        if np.shape(P0) != (hs.dim(x0.m),) * 2:
            raise ValueError(f"P0 has shape {np.shape(P0)}, the state {hs.dim(x0.m)} coordinates")
        if x0.p @ x0.p <= self.recentre_radius_m**2:
            return x0, P0, np.zeros(3)
        t = -x0.p
        T = hs.adjoint_translation(t, x0.m)  # (15 + 3m, 15 + 3m)
        P = T @ P0 @ T.T
        return hs.translate(x0, t), 0.5 * (P + P.T), -t

    def first_window(self, x0: hs.State, P0: np.ndarray) -> hw.HartleyWindow:
        """
        Constructs the initial single-node HartleyWindow with the prior as its arrival cost.
        Args:
            - x0: initial prior state in working frame
            - P0: initial left-invariant error covariance in working frame, shape (15 + 3m, 15 + 3m)
        Returns:
            - window: initial HartleyWindow before first-sample contact placement
        """
        return hw.first_window(x0, P0, self.kinematic_linearization)

    def first_sample(self, window: hw.HartleyWindow, sample: Sample) -> hw.HartleyWindow:
        """
        Augments contacts active at the first sample into the initial node via forward kinematics.
        Args:
            - window: initial single-node HartleyWindow
            - sample: first kinematic measurement sample
        Returns:
            - window: HartleyWindow with initial stance contacts placed and measured
        """
        check_contact_flags(sample)
        events = contact_step(np.zeros(len(sample.contact), dtype=bool), sample.contact, sample.fresh)
        return hw.place_first(window, sample.y, sample.J, np.flatnonzero(events.add).tolist(), self.kinematics)

    def add_interval(self, window: hw.HartleyWindow, interval: Interval, sample: Sample) -> hw.HartleyWindow:
        """
        Appends one IMU transition and terminal contact correction/removal/addition factors to the window.
        Args:
            - window: current HartleyWindow
            - interval: IMU interval ending at sample
            - sample: terminal kinematic measurement sample
        Returns:
            - window: extended HartleyWindow with the new terminal node and factors
        """
        check_contact_flags(sample)
        in_state = np.zeros(len(sample.contact), dtype=bool)
        in_state[list(window.nodes[-1].legs)] = True  # the window's: a sample that was refused changes nothing
        events = contact_step(in_state, sample.contact, sample.fresh)
        return hw.append(window, interval, sample.y, sample.J, np.flatnonzero(events.correct).tolist(),
                         np.flatnonzero(events.remove).tolist(), np.flatnonzero(events.add).tolist(), self.imu,
                         self.slip, self.kinematics)

    def working_frame(self, window: hw.HartleyWindow, origin: np.ndarray) -> tuple[hw.HartleyWindow, np.ndarray]:
        """
        Translates the window so the newest base lies at the origin whenever ||p_newest|| > recentre_radius_m.
        Args:
            - window: current HartleyWindow in working frame
            - origin: working-frame origin in world coordinates in m, shape (3,)
        Returns:
            - window: recentred HartleyWindow
            - origin: updated working-frame origin in world coordinates in m, shape (3,)
        """
        p = window.nodes[-1].p
        if p @ p <= self.recentre_radius_m**2:
            return window, origin
        return window.translate(-p), origin + p

    def world(self, x: hs.State, P: np.ndarray, origin: np.ndarray) -> tuple[hs.State, np.ndarray]:
        r"""
        Translates a working-frame state and left-invariant covariance back to world frame via Ad_G P Ad_G^\top.
        Args:
            - x: state in working frame
            - P: left-invariant error covariance in working frame, shape (15 + 3m, 15 + 3m)
            - origin: working-frame origin in world coordinates in m, shape (3,)
        Returns:
            - x_world: state in world frame
            - P_world: left-invariant error covariance in world frame, shape (15 + 3m, 15 + 3m)
        """
        if not np.any(origin):
            return x, P
        T = hs.adjoint_translation(origin, x.m)  # (15 + 3m, 15 + 3m)
        return hs.translate(x, origin), T @ P @ T.T


def hartley_inmhe(settings: WindowSettings, recentre_radius_m: float, imu: ImuNoise, slip: SlipNoise,
                  kinematics: KinematicNoise, solver: WindowSolver, options: object,
                  kinematic_linearization: str = "current") -> MovingHorizon:
    """
    Constructs a MovingHorizon estimator configured for Hartley's invariant model.
    Args:
        - settings: sliding-window horizon configuration
        - recentre_radius_m: working-frame recentring threshold in m
        - imu: IMU noise densities
        - slip: isotropic stance slip noise densities
        - kinematics: joint and foot kinematic noise parameters
        - solver: window optimization backend
        - options: backend-specific solver options
        - kinematic_linearization: measurement Jacobian point ("current" or "step_prior" for N = 0 EKF parity)
    Returns:
        - estimator: configured Hartley invariant MovingHorizon estimator
    """
    family = HartleyFamily(kinematic_linearization, recentre_radius_m, imu, slip, kinematics)
    return MovingHorizon(settings, family, solver, options)
