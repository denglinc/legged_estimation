"""
Common online estimator protocol: initialized from a prior, stepped sample-by-sample with IMU intervals and kinematic
measurements, and queried for the latest posterior state and error covariance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.sensors import StepInputs


@dataclass(frozen=True)
class StepReport:
    """Per-step kinematic innovation blocks and solver timing/convergence diagnostics."""

    k: int  # the sample index
    # innovations y_i - h_i(x^-), B, m, shape (m, 3); NaN for contacts not corrected; None for a window
    nu: np.ndarray | None
    # their covariance blocks, B, m^2, shape (m, 3, 3); NaN for contacts not corrected; None for a window
    S: np.ndarray | None
    status: str  # "ok" for a filter step; a window solver's status
    iterations: int  # solver iterations (0 for a filter)
    solve_seconds: float  # time in the solver (0 for a filter), s
    step_seconds: float  # time of the whole step, s
    success: bool = True  # whether the inference stopped by its rule


class Estimator(Protocol):
    """Stateful online estimator interface for a contact-aided model."""

    def start(self, x0: bs.State | hs.State, P0: np.ndarray) -> None:
        """
        Initializes the prior at the first sample before applying its measurements.
        Args:
            - x0: initial prior mean in world frame
            - P0: initial prior error covariance in world frame, shape (d, d)
        """

    def step(self, inputs: StepInputs) -> StepReport:
        """
        Advances the estimator across one IMU interval (None at the first sample) and kinematic sample.
        Args:
            - inputs: propagation interval ending at sample k and sample k measurements
        Returns:
            - report: per-step innovation and solver diagnostics
        """

    def newest(self) -> tuple[object, np.ndarray]:
        """
        Queries the latest posterior state and error covariance in world frame.
        Returns:
            - x: newest posterior state in world frame
            - P: newest error covariance in world frame, shape (d, d)
        """

    def working(self) -> tuple[object, np.ndarray, np.ndarray]:
        """
        Queries the latest posterior state and covariance in the estimator's working frame and its world origin.
        Returns:
            - x: newest posterior state in working frame
            - P: newest error covariance in working frame, shape (d, d)
            - origin: working-frame origin in world coordinates in m, shape (3,)
        """
