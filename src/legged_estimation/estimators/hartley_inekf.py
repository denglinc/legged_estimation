r"""
Right-invariant contact-aided EKF of Hartley et al. (RSS 2018, IJRR 2020) on SE_{2+m}(3) x R^6.
Holds right-invariant error \xi = Log(\hat X X^{-1}) and bias error \zeta = \hat\theta - \theta in relative
coordinates \zeta_{c_i} = \xi_{c_i} - \xi_p inside a working frame recentred within recentre_radius_m of the base,
with exact Van Loan process noise Q_k and contact lifecycle order correct -> remove -> add.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from legged_estimation.inference.kalman import gain, joseph, predict_covariance
from legged_estimation.lie import so3
from legged_estimation.models.hartley.measurement import innovation, relative_jacobian, world_noise
from legged_estimation.models.hartley.process import augmentation, kept, propagate, world_transition
from legged_estimation.models.hartley.state import (P_, R_, State, adjoint_translation, boxplus, dim, foot,
                                                    from_relative, relative_transition, to_relative, translate)
from legged_estimation.models.sensors import (ImuNoise, Interval, KinematicNoise, Sample, SlipNoise, StepInputs,
                                              contact_step, kinematic_covariance)
from legged_estimation.estimators.protocol import StepReport

@dataclass(frozen=True)
class InekfSettings:
    """Working-frame recentring radius and noise parameters for HartleyInEKF."""

    recentre_radius_m: float  # the working frame moves to the base beyond this distance, m
    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise

    def __post_init__(self) -> None:
        if not self.recentre_radius_m > 0.0:
            raise ValueError(f"recentre_radius_m must be positive, got {self.recentre_radius_m}")
        self.slip.isotropic_stance()


class HartleyInEKF:
    """Right-invariant contact-aided EKF maintaining state and relative-coordinate covariance in a working frame."""

    def __init__(self, settings: InekfSettings) -> None:
        self.settings = settings
        self.x: State | None = None
        self._Pr: np.ndarray | None = None
        self.origin = np.zeros(3)

    @property
    def P(self) -> np.ndarray:
        return from_relative(self._Pr, self.x.m)  # (15 + 3m, 15 + 3m)

    def start(self, x0: State, P0: np.ndarray) -> None:
        """
        Initializes the prior on base pose/velocity and IMU biases; contacts are augmented on the first step.
        Note: Rejects priors that already include contacts so initial kinematics y_0 are not used twice.
        Args:
            - x0: initial prior state in world frame with m = 0 contacts
            - P0: initial right-invariant error covariance, shape (15, 15)
        """
        if x0.m:
            raise ValueError(f"the prior holds contacts {x0.legs}: it covers the base and the biases, and the first "
                             "step adds the contacts")
        if np.shape(P0) != (dim(x0.m),) * 2:
            raise ValueError(f"P0 has shape {np.shape(P0)}, the state {dim(x0.m)} coordinates")
        self.x, self.origin = x0, np.zeros(3)
        self._Pr = to_relative(np.asarray(P0, dtype=float), x0.m)  # (15, 15)
        self._in_state = np.zeros(0, dtype=bool)
        self.recentre()

    def step(self, inputs: StepInputs) -> StepReport:
        """
        Propagates across the IMU interval (if present), then corrects, removes, and augments contacts and recentres.
        Args:
            - inputs: propagation interval (None at the first sample) and kinematic sample
        Returns:
            - report: step report containing body-frame innovations and covariance blocks
        """
        t0 = time.perf_counter()
        sample = inputs.sample
        if len(self._in_state) == 0:
            self._in_state = np.zeros(len(sample.contact), dtype=bool)
        if inputs.interval is not None:
            self.predict(inputs.interval)
        events = contact_step(self._in_state, sample.contact, sample.fresh)
        nu, S = self.correct(sample, np.flatnonzero(events.correct).tolist(), np.flatnonzero(events.add).tolist())
        self.remove(np.flatnonzero(events.remove).tolist())
        self.add(sample, np.flatnonzero(events.add).tolist())
        self._Pr = 0.5 * (self._Pr + self._Pr.T)
        self.recentre()
        self._in_state = events.in_state
        return StepReport(k=inputs.k, nu=nu, S=S, status="ok", iterations=0, solve_seconds=0.0,
                          step_seconds=time.perf_counter() - t0)

    def newest(self) -> tuple[State, np.ndarray]:
        """
        Maps the latest posterior state and right-invariant error covariance from the working frame to world frame.
        Returns:
            - x: posterior state in world frame
            - P: right-invariant error covariance in world frame, shape (15 + 3m, 15 + 3m)
        """
        if not np.any(self.origin):
            return self.x, self.P
        T = adjoint_translation(self.origin, self.x.m)  # (15 + 3m, 15 + 3m)
        return translate(self.x, self.origin), T @ self.P @ T.T

    def working(self) -> tuple[State, np.ndarray, np.ndarray]:
        """
        Queries the latest posterior state and invariant error covariance in the working frame and its world origin.
        Returns:
            - x: posterior state in working frame
            - P: right-invariant error covariance in working frame, shape (15 + 3m, 15 + 3m)
            - origin: working-frame origin in world coordinates in m, shape (3,)
        """
        return self.x, self.P, self.origin

    def recentre(self) -> None:
        r"""
        Shifts the working frame by t = -p when ||p|| > recentre_radius_m via x <- G x, P <- Ad_G P Ad_G^\top.
        """
        if self.x.p @ self.x.p <= self.settings.recentre_radius_m**2:
            return
        t = -self.x.p
        T = np.eye(len(self._Pr))
        T[P_, R_] = so3.skew(t)  # Ad_G in the relative coordinates: the contacts' rows do not change
        self.x, self.origin = translate(self.x, t), self.origin - t
        self._Pr = T @ self._Pr @ T.T
        self._Pr = 0.5 * (self._Pr + self._Pr.T)

    def predict(self, interval: Interval) -> None:
        """
        Propagates the mean (exact zero-order hold) and relative-coordinate covariance across one IMU interval.
        Args:
            - interval: IMU interval with optional per-contact slip scale
        """
        s, x = self.settings, self.x
        x_next = propagate(x, interval.a, interval.w, interval.dt)
        scale = None if interval.slip_scale is None else np.asarray(interval.slip_scale)[list(x.legs)]
        Phi, Q = world_transition(x, x_next, interval.w - x.b_w, interval.a - x.b_a, interval.dt, s.imu, s.slip, scale)
        Phi = relative_transition(Phi, x.m)  # (15 + 3m, 15 + 3m)
        Q = to_relative(Q, x.m)  # (15 + 3m, 15 + 3m)
        self.x = x_next
        self._Pr = predict_covariance(self._Pr, Phi, Q)

    def correct(self, sample: Sample, legs: list[int], added: list[int]) -> tuple[np.ndarray, np.ndarray]:
        r"""
        Applies left-invariant Joseph measurement correction for active stance contacts in legs.
        Note: Newly added contacts must have kinematic noise uncorrelated with all other contacts used on this step.
        Args:
            - sample: kinematic measurement sample for M robot contacts
            - legs: robot contact indices currently in the state to correct
            - added: robot contact indices to be augmented after correction
        Returns:
            - nu_out: body-frame innovations R^\top z_i in m (NaN for uncorrected contacts), shape (M, 3)
            - S_out: body-frame innovation covariances R^\top S_ii R in m^2 (NaN for uncorrected), shape (M, 3, 3)
        """
        contacts = len(sample.contact)
        nu_out = np.full((contacts, 3), np.nan)
        S_out = np.full((contacts, 3, 3), np.nan)
        if added:
            used = legs + added
            R_all = kinematic_covariance(sample.J[used], self.settings.kinematics)
            for r, i in enumerate(used):
                if i in added:
                    rows = slice(3 * r, 3 * r + 3)
                    others = np.delete(np.arange(3 * len(used)), np.arange(3 * r, 3 * r + 3))
                    if np.any(R_all[rows][:, others]):
                        raise ValueError(f"contact {i} is added with a noise correlated with another measured contact; "
                                         "the joint addition is not implemented: the legs' chains must share no joint")
        x = self.x
        if not legs:
            return nu_out, S_out
        R = x.R_WB
        columns = [x.column(i) for i in legs]
        Hm = relative_jacobian(x.m, columns)  # (3 * n_used, 15 + 3m)
        z = innovation(x, sample.y, legs)  # (3 * n_used,)
        N = world_noise(R, kinematic_covariance(sample.J[legs], self.settings.kinematics))  # (3 * n_used, 3 * n_used)
        K, S = gain(self._Pr, Hm, N)  # (15 + 3m, 3 * n_used), (3 * n_used, 3 * n_used)
        self._apply(K @ z)
        self._Pr = joseph(self._Pr, K, Hm, N)
        for r, i in enumerate(legs):
            rows = slice(3 * r, 3 * r + 3)
            nu_out[i] = R.T @ z[rows]
            S_out[i] = R.T @ S[rows, rows] @ R
        return nu_out, S_out

    def _apply(self, dz: np.ndarray) -> None:
        """
        Maps a relative-coordinate increment to SE_{2+m}(3) x R^6 and retracts on the left.
        Args:
            - dz: increment in relative error coordinates, shape (15 + 3m,)
        """
        x = self.x
        dx = dz.copy()
        for j in range(x.m):
            dx[foot(j)] += dz[P_]
        self.x = boxplus(x, dx)

    def remove(self, legs: list[int]) -> None:
        """
        Marginalizes lifted-off contacts out of the state and relative covariance.
        Args:
            - legs: robot contact indices in the state to remove
        """
        if not legs:
            return
        x = self.x
        gone = [x.column(i) for i in legs]
        keep = kept(x.m, gone)
        keep_cols = [j for j in range(x.m) if j not in gone]
        self._Pr = self._Pr[np.ix_(keep, keep)]  # (15 + 3 * m_kept, 15 + 3 * m_kept)
        self.x = State(R_WB=x.R_WB, v=x.v, p=x.p, feet=np.reshape(x.feet[keep_cols], (-1, 3)),  # (m_kept, 3)
                       legs=tuple(x.legs[j] for j in keep_cols), b_w=x.b_w, b_a=x.b_a)

    def add(self, sample: Sample, legs: list[int]) -> None:
        r"""
        Augments newly touched-down contacts at p + R y_i with P <- F_a P F_a^\top + G_a R_i G_a^\top.
        Args:
            - sample: kinematic measurement sample
            - legs: robot contact indices not currently in the state to augment
        """
        for i in legs:
            x = self.x
            if i in x.legs:
                raise ValueError(f"contact {i} is already in the state")
            F, G = augmentation(x.m, x.R_WB)  # (18 + 3m, 15 + 3m), (18 + 3m, 3)
            F[foot(x.m), P_] = 0.0  # the new contact relative to the base holds only its measurement noise
            R_i = kinematic_covariance(sample.J[[i]], self.settings.kinematics)  # (3, 3)
            self._Pr = F @ self._Pr @ F.T + G @ R_i @ G.T  # (18 + 3m, 18 + 3m)
            self.x = State(R_WB=x.R_WB, v=x.v, p=x.p, feet=np.vstack([np.reshape(x.feet, (-1, 3)),  # (m + 1, 3)
                                                                      x.p + x.R_WB @ sample.y[i]]),
                           legs=(*x.legs, i), b_w=x.b_w, b_a=x.b_a)
