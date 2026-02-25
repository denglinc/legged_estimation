r"""
Immutable sliding-window MHE problem for Bloesch's model:

    J(X) = 1/2 |W_0 \xi(x_s, x^a) + c_0|^2 + 1/2 \sum_j |W^f_j e^f_j|^2 + 1/2 \sum_j |W^y_j e^y_j|^2

Every node state carries all m contacts (with finite swing slip density in swing). Marginalizing x_s eliminates its
increment via QR over its incident arrival, transition, and kinematic factors and maps the carried square-root factor
R_{22} into invariant arrival coordinates at x_{s+1} via W_0 = R_{22} \Xi^\dagger.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from legged_estimation.lie import so3
from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.bloesch.process import propagate
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, Sample, SlipNoise
from legged_estimation.problems.arrays import WindowArrays
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.bloesch.factors import (Kinematic, Transition, arrival_curvature, arrival_residual,
                                                        in_arrival_coordinates, kinematic_curvature, kinematic_factor,
                                                        kinematic_residual, transition_curvature, transition_factor,
                                                        transition_residual)
from legged_estimation.problems.elimination import eliminate_first
from legged_estimation.problems.protocol import FactorBlock
from legged_estimation.problems.whitening import whitener


@dataclass(frozen=True)
class BloeschWindow:
    """Immutable chain of Bloesch states x_s..x_k with invariant arrival, transition, and kinematic factors."""

    nodes: tuple[bs.State, ...]
    arrival: SqrtArrival
    trans: tuple[Transition, ...] = ()
    kin: tuple[Kinematic | None, ...] = ()

    family = "bloesch"
    has_cost = True

    @property
    def tangent_dims(self) -> list[int]:
        return [bs.dim(x.m) for x in self.nodes]

    @property
    def state_dims(self) -> list[int]:
        return self.tangent_dims

    def linearize(self) -> list[FactorBlock]:
        """
        Evaluates all whitened factors (arrival, transitions, kinematics) at the current node states.
        Returns:
            - blocks: ordered list of FactorBlock instances
        """
        e, J = arrival_residual(self.arrival, self.nodes[0])
        out = [FactorBlock("arrival", (0,), e, (J,))]
        for j, t in enumerate(self.trans):
            e, A0, A1 = transition_residual(t, self.nodes[j], self.nodes[j + 1])
            out.append(FactorBlock("transition", (j, j + 1), e, (A0, A1)))
        for j, f in enumerate(self.kin):
            if f is not None:
                e, J = kinematic_residual(f, self.nodes[j])
                out.append(FactorBlock("kinematic", (j,), e, (J,)))
        return out

    def retract(self, increments: list[np.ndarray]) -> BloeschWindow:
        """
        Retracts every node state by its tangent increment via boxplus.
        Args:
            - increments: per-node tangent increments, each shape (15 + 3 * m,)
        Returns:
            - window: updated BloeschWindow
        """
        return replace(self, nodes=tuple(bs.boxplus(x, d) for x, d in zip(self.nodes, increments, strict=True)))

    def boxminus(self, other: BloeschWindow) -> list[np.ndarray]:
        """
        Computes per-node tangent differences relative to another BloeschWindow.
        Args:
            - other: reference BloeschWindow with matching node count and contacts
        Returns:
            - diffs: per-node tangent difference vectors, each shape (15 + 3 * m,)
        """
        return [bs.boxminus(a, b) for a, b in zip(self.nodes, other.nodes, strict=True)]

    def cost(self) -> float:
        r"""
        Evaluates the half-squared whitened residual objective 1/2 \sum_b |e_b|^2 at the current states.
        Returns:
            - cost_val: scalar MHE window cost
        """
        return 0.5 * sum(float(b.e @ b.e) for b in self.linearize())

    def exact_hessian(self) -> np.ndarray:
        """
        Assembles the exact dense Hessian (Gauss-Newton plus second-order curvature) across all n window nodes.
        Returns:
            - H: symmetrized exact Hessian matrix, shape (n * (15 + 3 * m), n * (15 + 3 * m))
        """
        d = bs.dim(self.nodes[0].m)
        H = np.zeros((d * len(self.nodes), d * len(self.nodes)))
        for b in self.linearize():
            first = b.nodes[0] * d
            J = np.hstack(b.J)
            size = J.shape[1]
            if b.kind == "arrival":
                C = arrival_curvature(self.arrival, self.nodes[0], b.e)
            elif b.kind == "transition":
                j = b.nodes[0]
                C = transition_curvature(self.trans[j], self.nodes[j], self.nodes[j + 1], b.e)
            else:
                j = b.nodes[0]
                C = kinematic_curvature(self.kin[j], self.nodes[j], b.e)
            H[first : first + size, first : first + size] += J.T @ J + C
        return 0.5 * (H + H.T)

    def unobservable_directions(self) -> np.ndarray:
        """
        Stacks per-node unobservable subspace matrices U(x_j) vertically over the window.
        Returns:
            - U: stacked unobservable directions matrix, shape (n * (15 + 3 * m), 4)
        """
        return np.vstack([bs.U_matrix(x) for x in self.nodes])

    def normalized(self) -> BloeschWindow:
        """
        Projects all node attitudes onto SO(3).
        Returns:
            - window: normalized BloeschWindow
        """
        return replace(self, nodes=tuple(replace(x, R_WB=so3.project(x.R_WB)) for x in self.nodes))

    def marginalize_oldest(self) -> BloeschWindow:
        """
        Marginalizes the oldest state into a new invariant arrival factor anchored at the second state.
        Returns:
            - window: shortened BloeschWindow
        """
        if len(self.nodes) < 2:
            raise ValueError("Nothing to marginalize into.")
        x0, x1, t = self.nodes[0], self.nodes[1], self.trans[0]
        e, J = arrival_residual(self.arrival, x0)
        blocks = [FactorBlock("arrival", (0,), e, (J,))]
        e, A0, A1 = transition_residual(t, x0, x1)
        blocks.append(FactorBlock("transition", (0, 1), e, (A0, A1)))
        if self.kin[0] is not None:
            e, J = kinematic_residual(self.kin[0], x0)
            blocks.append(FactorBlock("kinematic", (0,), e, (J,)))
        d = bs.dim(x1.m)
        T22, c0 = eliminate_first(blocks, bs.dim(x0.m), list(range(d)))
        W0 = in_arrival_coordinates(T22, x1)
        return replace(self, nodes=self.nodes[1:], arrival=SqrtArrival(x1, W0, np.arange(W0.shape[1]), c0),
                       trans=self.trans[1:],
                       kin=self.kin[1:])

    def to_arrays(self) -> WindowArrays:
        """
        Serializes the window into flat WindowArrays for native/solver back-ends.
        Returns:
            - arrays: WindowArrays representation
        """
        a = self.arrival
        legs = tuple(range(self.nodes[0].m))
        return WindowArrays(
            family=self.family, states=[x.pack() for x in self.nodes], legs=[legs for _ in self.nodes],
            anchor=a.anchor.pack(),
            anchor_legs=legs, W0=a.W0, S0=a.S0, c0=a.c0, kinematic_linearization="current",
            imu=[(t.a, t.w, t.dt) for t in self.trans], transition_legs=[legs for _ in self.trans],
            W_transition=[t.W for t in self.trans], y=[None if f is None else f.y for f in self.kin],
            measured=[None if f is None else f.legs for f in self.kin], placed=[None for _ in self.kin],
            W_kinematic=[None if f is None else f.W for f in self.kin], frozen=[None for _ in self.kin])


def window_from_arrays(a: WindowArrays) -> BloeschWindow:
    """
    Reconstructs a BloeschWindow from its WindowArrays serialization.
    Args:
        - a: WindowArrays serialization of a Bloesch window
    Returns:
        - window: reconstructed BloeschWindow
    """
    m = len(a.legs[0])
    kin = [None if legs is None else Kinematic(y, tuple(legs), W) for y, legs,
           W in zip(a.y, a.measured, a.W_kinematic, strict=True)]
    trans = [Transition(i[0], i[1], i[2], W) for i, W in zip(a.imu, a.W_transition, strict=True)]
    return BloeschWindow(nodes=tuple(bs.State.unpack(z, m) for z in a.states),
                         arrival=SqrtArrival(bs.State.unpack(a.anchor, m), a.W0, a.S0, a.c0),
                         trans=tuple(trans), kin=tuple(kin))


def first_window(x0: bs.State, P0: np.ndarray) -> BloeschWindow:
    r"""
    Initializes a single-node BloeschWindow at x0 with Gaussian prior P0 mapped into invariant arrival coordinates
    W_0 = L^{-1} \Xi^\dagger.
    Args:
        - x0: initial prior mean state with m contacts
        - P0: initial prior covariance, shape (15 + 3 * m, 15 + 3 * m)
    Returns:
        - window: single-node BloeschWindow before kinematic measurements
    """
    W0 = in_arrival_coordinates(whitener(P0), x0)
    return BloeschWindow(nodes=(x0,), arrival=SqrtArrival(x0, W0, np.arange(W0.shape[1]), np.zeros(bs.dim(x0.m))),
                         kin=(None,))


def measure(window: BloeschWindow, sample: Sample, noise: KinematicNoise) -> BloeschWindow:
    """
    Attaches the kinematic measurement factor for sample to the newest node of window.
    Args:
        - window: current BloeschWindow
        - sample: kinematic measurements and use mask at the newest node
        - noise: per-sample kinematic noise variances
    Returns:
        - window: updated BloeschWindow with newest kinematic factor set
    """
    return replace(window, kin=(*window.kin[:-1], kinematic_factor(sample.y, sample.J, sample.kin_use, noise)))


def append(window: BloeschWindow, interval: Interval, imu: ImuNoise, slip: SlipNoise) -> BloeschWindow:
    """
    Propagates a new state across interval and appends it with its frozen-whitener transition factor.
    Args:
        - window: current BloeschWindow
        - interval: IMU interval readings and stance flags
        - imu: continuous-time IMU noise densities
        - slip: stance and swing contact slip noise densities
    Returns:
        - window: extended BloeschWindow
    """
    if not interval.dt > 0.0:
        raise ValueError(f"an interval of {interval.dt} s cannot add a state")
    x_k = window.nodes[-1]
    return replace(window, nodes=(*window.nodes, propagate(x_k, interval.a, interval.w, interval.dt)),
                   trans=(*window.trans, transition_factor(x_k, interval, imu, slip)), kin=(*window.kin, None))
