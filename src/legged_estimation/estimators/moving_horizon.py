r"""
Generic sliding-window moving-horizon estimator over a horizon of N IMU intervals.
Appends a new state and measurement factors on each sample, marginalizes oldest states while node count exceeds N + 1,
solves from the warm start via a WindowSolver, and extracts the newest state and marginal block of \Lambda^{-1}.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from legged_estimation.estimators.protocol import StepReport
from legged_estimation.inference.protocol import WindowSolver
from legged_estimation.inference.reference_gn import newest_covariance
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.sensors import Interval, Sample, StepInputs
from legged_estimation.problems.protocol import WindowProblem


@dataclass(frozen=True)
class WindowSettings:
    """Horizon configuration shared by moving-horizon estimators."""

    horizon: int  # N, the number of intervals the window spans


class Family(Protocol):
    """Model-specific window construction and working-frame transformations for MovingHorizon."""

    def prior_in_working_frame(self, x0: bs.State | hs.State,
                               P0: np.ndarray) -> tuple[bs.State | hs.State, np.ndarray, np.ndarray]:
        """
        Validates P0 shape and expresses the initial prior in the model's working frame.
        Args:
            - x0: initial prior mean in world frame
            - P0: initial prior error covariance in world frame, shape (d, d)
        Returns:
            - x0_work: initial prior mean in working frame
            - P0_work: initial prior error covariance in working frame, shape (d, d)
            - origin: working-frame origin in world coordinates in m, shape (3,)
        """

    def first_window(self, x0: bs.State | hs.State, P0: np.ndarray) -> WindowProblem:
        """
        Builds the single-node arrival window at the first sample before applying its measurements.
        Args:
            - x0: initial prior mean in working frame
            - P0: initial prior error covariance in working frame, shape (d, d)
        Returns:
            - window: initial WindowProblem holding the arrival prior
        """

    def first_sample(self, window: WindowProblem, sample: Sample) -> WindowProblem:
        """
        Attaches the first sample's kinematic measurements or contact placements to the initial window.
        Args:
            - window: single-node arrival window
            - sample: first kinematic measurement sample
        Returns:
            - window: updated WindowProblem with first-sample measurements
        """

    def add_interval(self, window: WindowProblem, interval: Interval, sample: Sample) -> WindowProblem:
        """
        Appends one IMU transition interval and the terminal sample's kinematic measurements to the window.
        Args:
            - window: current WindowProblem
            - interval: IMU interval ending at sample
            - sample: terminal kinematic measurement sample
        Returns:
            - window: extended WindowProblem with the new terminal node and factors
        """

    def working_frame(self, window: WindowProblem, origin: np.ndarray) -> tuple[WindowProblem, np.ndarray]:
        """
        Recentres the window's working frame if needed and updates its world origin.
        Args:
            - window: current WindowProblem in working frame
            - origin: current working-frame origin in world coordinates in m, shape (3,)
        Returns:
            - window: recentred WindowProblem
            - origin: updated working-frame origin in world coordinates in m, shape (3,)
        """

    def world(self, x: bs.State | hs.State, P: np.ndarray,
              origin: np.ndarray) -> tuple[bs.State | hs.State, np.ndarray]:
        """
        Maps a working-frame state and error covariance back to world coordinates.
        Args:
            - x: state in working frame
            - P: error covariance in working frame, shape (d, d)
            - origin: working-frame origin in world coordinates in m, shape (3,)
        Returns:
            - x_world: state in world frame
            - P_world: error covariance in world frame, shape (d, d)
        """


class MovingHorizon:
    """Sliding-window moving-horizon estimator coupling a model Family with a WindowSolver."""

    def __init__(self, settings: WindowSettings, family: Family, solver: WindowSolver, options: object) -> None:
        if settings.horizon < 0:
            raise ValueError(f"the horizon must not be negative, got {settings.horizon}")
        self.settings, self.family, self.solver, self.options = settings, family, solver, options
        self.window = None
        self.origin = np.zeros(3)
        self._taken = False
        self._covariance = None

    def start(self, x0: bs.State | hs.State, P0: np.ndarray) -> None:
        """
        Initializes the single-node arrival window from the prior at the first sample.
        Args:
            - x0: initial prior state in world frame
            - P0: initial prior error covariance in world frame, shape (d, d)
        """
        self.window, self.origin = None, np.zeros(3)  # a prior that was refused leaves no run to step on
        self._taken, self._covariance = False, None
        x0, P0, origin = self.family.prior_in_working_frame(x0, np.asarray(P0, dtype=float))
        self.window, self.origin = self.family.first_window(x0, P0), origin

    def step(self, inputs: StepInputs) -> StepReport:
        """
        Appends one sample, marginalizes states beyond horizon N, recentres, and solves the window.
        Args:
            - inputs: IMU interval (None at the first sample) and kinematic sample
        Returns:
            - report: solver diagnostics with filter fields nu and S set to None
        """
        t0 = time.perf_counter()
        if self.window is None:
            raise ValueError("no prior: start the estimator first")
        interval = inputs.interval
        if interval is None:
            if self._taken:
                raise ValueError(f"sample {inputs.k}: only the first sample comes with no interval")
            window = self.family.first_sample(self.window, inputs.sample)
        else:
            window = self.family.add_interval(self.window, interval, inputs.sample)
        while len(window.nodes) - 1 > self.settings.horizon:
            window = window.marginalize_oldest()
        window, origin = self.family.working_frame(window, self.origin)
        solution = self.solver.solve(window, self.options)
        # all kept until here: a sample that was refused changes nothing
        self.window, self.origin, self._taken = solution.problem, origin, True
        self._covariance = solution.newest_covariance
        return StepReport(k=inputs.k, nu=None, S=None, status=solution.status, iterations=solution.iterations,
                          solve_seconds=solution.seconds, step_seconds=time.perf_counter() - t0,
                          success=solution.success)

    def working(self) -> tuple[object, np.ndarray, np.ndarray]:
        """
        Queries the newest window state, marginal error covariance in the working frame, and working-frame origin.
        Returns:
            - x: newest window state in working frame
            - P: newest marginal error covariance in working frame, shape (d, d)
            - origin: working-frame origin in world coordinates in m, shape (3,)
        """
        if self.window is None:
            raise ValueError("no prior: start the estimator first")
        if self._covariance is None:
            self._covariance = newest_covariance(self.window)
        return self.window.nodes[-1], self._covariance, self.origin

    def newest(self) -> tuple[object, np.ndarray]:
        """
        Queries the newest window state and marginal error covariance in world coordinates.
        Returns:
            - x: newest window state in world frame
            - P: newest marginal error covariance in world frame, shape (d, d)
        """
        return self.family.world(*self.working())
