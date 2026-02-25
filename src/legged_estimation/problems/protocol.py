r"""
Model-agnostic sliding-window solver interface: a chain of node states with unary and consecutive pairwise whitened
factors:

    e_f(x \boxplus d) = e_f(x) + J_f d + O(|d|^2),  cost = 1/2 \sum_f |e_f|^2  (when has_cost is True)

Hartley's window freezes the arrival Jacobian at the anchor, so A^\top e is not the gradient of an objective and
has_cost is False.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from legged_estimation.problems.arrays import WindowArrays


@dataclass(frozen=True)
class FactorBlock:
    """Single whitened factor residual and per-node Jacobians at the current window states."""

    kind: str  # "arrival", "transition", or "kinematic"
    nodes: tuple[int, ...]  # touched node index (j,) or consecutive pair (j, j + 1)
    e: np.ndarray  # whitened residual, shape (r,)
    J: tuple[np.ndarray, ...]  # Jacobian w.r.t. each touched node's increment, each shape (r, d_node)


class WindowProblem(Protocol):
    """Protocol implemented by Bloesch and Hartley sliding-window MHE problems."""

    family: str  # "bloesch" or "hartley"
    has_cost: bool  # whether A^T e is the gradient of 1/2 sum |e|^2
    nodes: tuple  # window node states, oldest first

    @property
    def tangent_dims(self) -> list[int]:
        """Per-node tangent increment dimensions."""

    @property
    def state_dims(self) -> list[int]:
        """Per-node model-state tangent dimensions (equal to tangent_dims)."""

    def linearize(self) -> list[FactorBlock]:
        """
        Evaluates all whitened factors (arrival, transitions, kinematics) at the current node states.
        Returns:
            - blocks: ordered list of FactorBlock instances
        """

    def retract(self, increments: list[np.ndarray]) -> WindowProblem:
        """
        Retracts every node state by its tangent increment.
        Args:
            - increments: per-node tangent increments, each shape (d_j,)
        Returns:
            - window: updated WindowProblem
        """

    def boxminus(self, other: WindowProblem) -> list[np.ndarray]:
        """
        Computes per-node tangent differences relative to another window with matching contacts.
        Args:
            - other: reference WindowProblem
        Returns:
            - diffs: per-node tangent difference vectors, each shape (d_j,)
        """

    def cost(self) -> float:
        r"""
        Evaluates 1/2 \sum_f |e_f|^2 for windows with has_cost == True.
        Returns:
            - cost_val: half-squared whitened residual sum
        """

    def unobservable_directions(self) -> np.ndarray:
        """
        Builds the 4-column unobservable subspace basis stacked across all window nodes.
        Returns:
            - U: stacked unobservable directions matrix, shape (sum_j d_j, 4)
        """

    def normalized(self) -> WindowProblem:
        """
        Projects all node attitudes onto SO(3).
        Returns:
            - window: normalized WindowProblem
        """

    def marginalize_oldest(self) -> WindowProblem:
        """
        Marginalizes the oldest node and its incident factors into a new arrival factor on node 1.
        Returns:
            - window: shortened WindowProblem
        """

    def to_arrays(self) -> WindowArrays:
        """
        Serializes the window into flat WindowArrays for native/solver back-ends.
        Returns:
            - arrays: WindowArrays representation
        """
