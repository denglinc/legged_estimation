"""
Stateful C++ Gauss-Newton MHE sessions conforming to the Estimator protocol.
Delegates window maintenance, Schur marginalization, working-frame shifts, and Gauss-Newton solves to the compiled C++
kernel while computing contact lifecycle flags and full 3M x 3M kinematic covariances in Python.
"""

from __future__ import annotations

import numpy as np

from legged_estimation.estimators.hartley_inmhe import HartleyFamily, check_contact_flags
from legged_estimation.estimators.moving_horizon import WindowSettings
from legged_estimation.estimators.protocol import StepReport
from legged_estimation.inference.gn import kernel_module, policy_fields
from legged_estimation.inference.policies import BloeschGN, Converged, Fixed, P3
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.sensors import (ImuNoise, Interval, KinematicNoise, SlipNoise, StepInputs, contact_step,
                                              kinematic_covariance)
from legged_estimation.problems.elimination import UndeterminedNode
from legged_estimation.problems.whitening import whitener


def _bits(flags: np.ndarray) -> int:
    return sum(1 << int(i) for i in np.flatnonzero(flags))


def _scale(interval: Interval) -> np.ndarray | None:
    return None if interval.slip_scale is None else np.ascontiguousarray(interval.slip_scale, dtype=float)


def _report(inputs: StepInputs, result: tuple) -> StepReport:
    """
    Translates a C++ kernel step tuple into a StepReport or raises the corresponding Python exception.
    Args:
        - inputs: step inputs for sample index reporting
        - result: 6-tuple (what, status, success, steps, solve_seconds, step_seconds) from C++ kernel
    Returns:
        - report: populated StepReport with nu and S set to None
    """
    what, status, success, steps, solve_seconds, step_seconds = result
    if what == "bad_input":
        raise ValueError(f"sample {inputs.k}: the kernel refused input that is not finite, an interval that is not "
                         "positive or a later sample with no interval")
    if what == "bad_events":
        raise ValueError(f"sample {inputs.k}: contact events the state cannot have")
    if what == "bad_noise":
        raise np.linalg.LinAlgError(f"sample {inputs.k}: a covariance of the new factors is not positive definite")
    if what == "undetermined":
        raise UndeterminedNode(f"sample {inputs.k}: a node is not determined by the factors that touch it")
    return StepReport(k=inputs.k, nu=None, S=None, status=status, iterations=steps, solve_seconds=solve_seconds,
                      step_seconds=step_seconds, success=success)


def _check_prior(x0: bs.State | hs.State, P0: np.ndarray) -> np.ndarray:
    """
    Validates that the prior mean is finite and the prior covariance is symmetric positive definite.
    Args:
        - x0: initial prior state
        - P0: initial prior covariance, shape (d, d)
    Returns:
        - P0: validated float64 prior covariance, shape (d, d)
    Raises:
        - ValueError: if x0 contains non-finite values
        - np.linalg.LinAlgError: if P0 is not positive definite
    """
    if not np.all(np.isfinite(x0.pack())):
        raise ValueError("the prior's mean is not finite")
    P0 = np.asarray(P0, dtype=float)
    whitener(P0)
    return P0


class HartleySession:
    """Hartley invariant MHE backed by the compiled C++ HartleyKernel, allocated on the first sample."""

    def __init__(self, settings: WindowSettings, recentre_radius_m: float, imu: ImuNoise, slip: SlipNoise,
                 kinematics: KinematicNoise, policy: Converged | P3 | Fixed) -> None:
        if settings.horizon < 0:
            raise ValueError(f"the horizon must not be negative, got {settings.horizon}")
        self.settings, self.kinematics = settings, kinematics
        self.family = HartleyFamily("current", recentre_radius_m, imu, slip, kinematics)
        self.policy = policy
        self.imu, self.slip = imu, slip
        self.kernel = None
        self.prior = None
        self.in_state = np.zeros(0, dtype=bool)

    def _make_kernel(self, contacts: int) -> None:
        if self.prior is None:
            raise ValueError("no prior: start the estimator first")
        imu = self.imu
        kernel = kernel_module().HartleyKernel(
            horizon=self.settings.horizon, contacts=contacts, recentre_radius_m=self.family.recentre_radius_m,
            sigma2_a=tuple(imu.sigma2_a.tolist()), sigma2_w=imu.sigma2_w, sigma2_bw=imu.sigma2_bw,
            sigma2_ba=imu.sigma2_ba, sigma2_c=self.slip.isotropic_stance(), policy=policy_fields(self.policy))
        x0, P0 = self.prior
        if not kernel.start(x0.pack(), P0):
            raise ValueError("the prior is not finite or not positive definite")
        self.kernel = kernel

    def start(self, x0: hs.State, P0: np.ndarray) -> None:
        """
        Records and validates the zero-contact initial prior before the first sample constructs the kernel.
        Args:
            - x0: initial prior state without contacts
            - P0: initial left-invariant error covariance, shape (15, 15)
        """
        if x0.m:
            raise ValueError(f"the prior holds contacts {x0.legs}: it covers the base and the biases, and the first "
                             "sample places the contacts")
        if np.shape(P0) != (hs.dim(x0.m),) * 2:
            raise ValueError(f"P0 has shape {np.shape(P0)}, the state {hs.dim(x0.m)} coordinates")
        self.prior, self.kernel = None, None
        self.prior = (x0, _check_prior(x0, P0))
        self.in_state = np.zeros(0, dtype=bool)

    def step(self, inputs: StepInputs) -> StepReport:
        """
        Advances the C++ Hartley MHE kernel by one IMU interval (if present) and kinematic sample.
        Args:
            - inputs: IMU interval (None at the first sample) and kinematic sample
        Returns:
            - report: solver step report
        """
        made_here = self.kernel is None
        if made_here:
            self._make_kernel(len(inputs.sample.contact))
        try:
            return self._take(inputs)
        except Exception:
            if made_here:
                self.kernel = None  # a sample that was refused changes nothing, the robot's size among it
            raise

    def _take(self, inputs: StepInputs) -> StepReport:
        sample, interval = inputs.sample, inputs.interval
        y = np.ascontiguousarray(sample.y, dtype=float)  # (M, 3)
        check_contact_flags(sample)
        R_y = kinematic_covariance(sample.J, self.kinematics)  # (3M, 3M)
        if interval is None:
            events = contact_step(np.zeros(len(sample.contact), dtype=bool), sample.contact, sample.fresh)
            report = _report(inputs, self.kernel.step(None, None, 0.0, y, R_y, 0, 0, _bits(events.add)))
            self.in_state = events.in_state
            return report
        a, w = np.ascontiguousarray(interval.a, dtype=float), np.ascontiguousarray(interval.w, dtype=float)
        # empty until a first sample was taken: no contact is in the state
        before = self.in_state if len(self.in_state) else np.zeros(len(sample.contact), dtype=bool)
        events = contact_step(before, sample.contact, sample.fresh)
        report = _report(inputs, self.kernel.step(a, w, interval.dt, y, R_y, _bits(events.correct),
                                                  _bits(events.remove), _bits(events.add), _scale(interval)))
        self.in_state = events.in_state
        return report

    def working(self) -> tuple[hs.State, np.ndarray, np.ndarray]:
        """
        Queries the newest state, left-invariant covariance in the working frame, and working-frame origin.
        Returns:
            - x: newest state in working frame (initial prior before first sample)
            - P: newest left-invariant error covariance in working frame, shape (15 + 3m, 15 + 3m)
            - origin: working-frame origin in world coordinates in m, shape (3,)
        """
        if self.prior is None:
            raise ValueError("no prior: start the estimator first")
        if self.kernel is None:
            return self.prior[0], self.prior[1], np.zeros(3)
        out = self.kernel.working()
        if out is None:
            raise UndeterminedNode("the newest state's window does not factorize")
        z, legs, P, origin = out
        return hs.State.unpack(z, tuple(legs)), P, origin

    def newest(self) -> tuple[hs.State, np.ndarray]:
        """
        Queries the newest state and left-invariant error covariance in world coordinates.
        Returns:
            - x: newest state in world frame
            - P: newest left-invariant error covariance in world frame, shape (15 + 3m, 15 + 3m)
        """
        return self.family.world(*self.working())


class BloeschSession:
    """Bloesch MHE with observability-preserving arrival prior backed by the compiled C++ BloeschKernel."""

    def __init__(self, settings: WindowSettings, imu: ImuNoise, slip: SlipNoise, kinematics: KinematicNoise,
                 policy: Converged | P3 | BloeschGN | Fixed) -> None:
        if settings.horizon < 0:
            raise ValueError(f"the horizon must not be negative, got {settings.horizon}")
        self.settings, self.imu, self.slip, self.kinematics, self.policy = settings, imu, slip, kinematics, policy
        self.kernel = None
        self.contacts = 0  # the kernel's: its states hold every contact, set by start

    def start(self, x0: bs.State, P0: np.ndarray) -> None:
        """
        Allocates and initializes the C++ BloeschKernel from the initial prior at the first sample.
        Args:
            - x0: initial prior state with m contacts
            - P0: initial prior error covariance, shape (15 + 3m, 15 + 3m)
        """
        if np.shape(P0) != (bs.dim(x0.m),) * 2:
            raise ValueError(f"P0 has shape {np.shape(P0)}, the state {bs.dim(x0.m)} coordinates")
        self.kernel = None
        P0 = _check_prior(x0, P0)
        imu, slip = self.imu, self.slip
        kernel = kernel_module().BloeschKernel(
            horizon=self.settings.horizon, contacts=x0.m, sigma2_a=tuple(imu.sigma2_a.tolist()), sigma2_w=imu.sigma2_w,
            sigma2_ba=imu.sigma2_ba, sigma2_bw=imu.sigma2_bw, stance=tuple(slip.stance.tolist()),
            swing=tuple(slip.swing.tolist()), policy=policy_fields(self.policy))
        if not kernel.start(x0.pack(), P0):
            raise ValueError("the prior is not finite or not positive definite")
        self.kernel, self.contacts = kernel, x0.m

    def step(self, inputs: StepInputs) -> StepReport:
        """
        Advances the C++ Bloesch MHE kernel by one IMU interval (if present) and kinematic sample.
        Args:
            - inputs: IMU interval (None at the first sample) and kinematic sample
        Returns:
            - report: solver step report
        """
        if self.kernel is None:
            raise ValueError("no prior: start the estimator first")
        sample, interval = inputs.sample, inputs.interval
        y = np.ascontiguousarray(sample.y, dtype=float)  # (m, 3)
        if len(sample.kin_use) != len(sample.y):
            raise ValueError(f"the use flags name {len(sample.kin_use)} contacts, the sample holds {len(sample.y)}")
        R_y = kinematic_covariance(sample.J, self.kinematics)  # (3m, 3m)
        use = _bits(sample.kin_use)
        if interval is None:
            return _report(inputs, self.kernel.step(None, None, 0.0, y, R_y, 0, use))
        if len(interval.stance) != len(sample.y):
            raise ValueError(f"the stance flags name {len(interval.stance)} contacts, the sample holds {len(sample.y)}")
        return _report(inputs, self.kernel.step(np.ascontiguousarray(interval.a, dtype=float),
                                                np.ascontiguousarray(interval.w, dtype=float), interval.dt, y, R_y,
                                                _bits(interval.stance), use, _scale(interval)))

    def working(self) -> tuple[bs.State, np.ndarray, np.ndarray]:
        """
        Queries the newest state, marginal error covariance, and zero world-frame origin.
        Returns:
            - x: newest state in world frame
            - P: newest marginal error covariance, shape (15 + 3m, 15 + 3m)
            - origin: zero working-frame origin in m, shape (3,)
        """
        if self.kernel is None:
            raise ValueError("no prior: start the estimator first")
        out = self.kernel.working()
        if out is None:
            raise UndeterminedNode("the newest state's window does not factorize")
        return bs.State.unpack(out[0], self.contacts), out[1], np.zeros(3)

    def newest(self) -> tuple[bs.State, np.ndarray]:
        """
        Queries the newest state and marginal error covariance in world coordinates.
        Returns:
            - x: newest state in world frame
            - P: newest marginal error covariance, shape (15 + 3m, 15 + 3m)
        """
        x, P, _ = self.working()
        return x, P
