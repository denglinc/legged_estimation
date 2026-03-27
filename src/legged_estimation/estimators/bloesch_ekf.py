r"""
Observability-constrained contact-aided EKF of Bloesch et al. (RSS 2012) on models/bloesch.
Propagates x_{k+1}^- = f(x_k^+), P_{k+1}^- = F_k^* P_k^+ F_k^{*\top} + Q_k, and applies right-boxplus Joseph updates
x^+ = x^- \boxplus K \nu with F_k^* and H_k^* linearized at first-estimate stance footholds to keep world position
and yaw unobservable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from legged_estimation.inference.kalman import gain, joseph, predict_covariance
from legged_estimation.models.bloesch.measurement import H_matrix, h
from legged_estimation.models.bloesch.process import F_constrained, Q_world, foot_densities, propagate
from legged_estimation.models.bloesch.state import State, boxplus, dim
from legged_estimation.models.sensors import (ImuNoise, Interval, KinematicNoise, Sample, SlipNoise, StepInputs,
                                              kinematic_covariance)
from legged_estimation.estimators.protocol import StepReport

@dataclass(frozen=True)
class EkfSettings:
    """Process and kinematic measurement noise parameters for BloeschEKF."""

    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise


class BloeschEKF:
    """Observability-constrained contact-aided EKF tracking base state, m footholds, and IMU biases in world frame."""

    def __init__(self, settings: EkfSettings) -> None:
        self.settings = settings
        self.x: State | None = None
        self.P: np.ndarray | None = None

    def start(self, x0: State, P0: np.ndarray) -> None:
        """
        Initializes the filter prior at the first sample.
        Args:
            - x0: initial prior state with m contacts
            - P0: initial prior error covariance, shape (15 + 3m, 15 + 3m)
        """
        if np.shape(P0) != (dim(x0.m),) * 2:
            raise ValueError(f"P0 has shape {np.shape(P0)}, the state {dim(x0.m)} coordinates")
        self.x, self.P = x0, np.array(P0, dtype=float)
        # the prior of the current step, each contact's linearization point, and the stance flags of the previous
        # interval (a contact in stance there keeps its point)
        self.prior = x0
        self.feet_star = x0.feet.copy()  # (m, 3)
        self.stance_prev = np.zeros(x0.m, dtype=bool)

    def step(self, inputs: StepInputs) -> StepReport:
        """
        Predicts across the IMU interval (if present) and updates with the sample's kinematic measurements.
        Args:
            - inputs: propagation interval (None at the first sample) and kinematic sample
        Returns:
            - report: step report containing body-frame innovations and covariance blocks
        """
        t0 = time.perf_counter()
        if inputs.interval is not None:
            self.predict(inputs.interval)
        nu, S = self.update(inputs.sample)
        return StepReport(k=inputs.k, nu=nu, S=S, status="ok", iterations=0, solve_seconds=0.0,
                          step_seconds=time.perf_counter() - t0)

    def newest(self) -> tuple[State, np.ndarray]:
        """
        Queries the latest posterior state and error covariance in world frame.
        Returns:
            - x: posterior state in world frame
            - P: posterior error covariance, shape (15 + 3m, 15 + 3m)
        """
        return self.x, self.P

    def working(self) -> tuple[State, np.ndarray, np.ndarray]:
        """
        Queries the latest posterior state, covariance, and zero origin (world frame is the working frame).
        Returns:
            - x: posterior state in world frame
            - P: posterior error covariance, shape (15 + 3m, 15 + 3m)
            - origin: zero working-frame origin in m, shape (3,)
        """
        return self.x, self.P, np.zeros(3)

    def predict(self, interval: Interval) -> None:
        """
        Propagates the state mean and covariance across one IMU interval using observability-constrained F_k^*.
        Args:
            - interval: IMU propagation interval with stance flags and optional slip scale
        """
        s = self.settings
        a, w, dt = interval.a, interval.w, interval.dt
        slip = foot_densities(interval.stance, s.slip, interval.slip_scale)
        # Q belongs to the posterior at the start of the interval
        Q = Q_world(self.x, w, dt, s.imu, slip)  # (15 + 3m, 15 + 3m)
        x_next = propagate(self.x, a, w, dt)
        stance = np.asarray(interval.stance, dtype=bool)
        touchdown = stance & ~self.stance_prev  # first stance interval: its prior at k is the first estimate
        self.feet_star[touchdown] = self.prior.feet[touchdown]
        self.stance_prev = stance.copy()
        F = F_constrained(self.prior, x_next, dt)  # (15 + 3m, 15 + 3m)
        self.x = self.prior = x_next
        self.P = predict_covariance(self.P, F, Q)

    def linearization_point(self) -> State:
        r"""
        Constructs the measurement linearization point x_k^* preserving H_k U(x_k^*) = 0 across split updates.
        Returns:
            - x_star: step prior state with stance contacts pinned to their touchdown prior footholds
        """
        moving = ~self.stance_prev
        self.feet_star[moving] = self.prior.feet[moving]
        p = self.prior
        return State(p.p, p.v, p.R_WB, self.feet_star.copy(), p.b_a, p.b_w)

    def update(self, sample: Sample) -> tuple[np.ndarray, np.ndarray]:
        """
        Applies a Joseph-form Kalman measurement update for contacts active in sample.kin_use.
        Args:
            - sample: kinematic measurement sample with per-contact active mask kin_use
        Returns:
            - nu_out: body-frame kinematic innovations in m (NaN for unused contacts), shape (m, 3)
            - S_out: body-frame innovation covariance blocks in m^2 (NaN for unused contacts), shape (m, 3, 3)
        """
        m = self.x.m
        legs = np.flatnonzero(sample.kin_use)
        nu_out = np.full((m, 3), np.nan)
        S_out = np.full((m, 3, 3), np.nan)
        if len(legs) == 0:
            return nu_out, S_out
        H = H_matrix(self.linearization_point(), legs)  # (3 * n_used, 15 + 3m)
        nu = (sample.y - h(self.x))[legs].ravel()  # (3 * n_used,)
        R = kinematic_covariance(sample.J[legs], self.settings.kinematics)  # (3 * n_used, 3 * n_used)
        K, S = gain(self.P, H, R)  # (15 + 3m, 3 * n_used), (3 * n_used, 3 * n_used)
        self.x = boxplus(self.x, K @ nu)
        self.P = joseph(self.P, K, H, R)
        for n, i in enumerate(legs):
            nu_out[i] = nu[3 * n : 3 * n + 3]
            S_out[i] = S[3 * n : 3 * n + 3, 3 * n : 3 * n + 3]
        return nu_out, S_out
