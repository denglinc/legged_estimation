r"""
Immutable sliding-window MHE problem for Hartley's right-invariant model:

    x_{k+1} <- f_k(\pi x_k),  \hat p_{c_i} = \hat p_b + \hat R y_{i,k+1},  P_{k+1} = [\Lambda^{-1}]_{k+1,k+1}

Because the arrival factor freezes its Jacobian W_0 S_0 at the anchor, A^\top e is not the gradient of a scalar cost
(has_cost is False) and Gauss-Newton iterations converge directly to the first-estimate fixed point without line search.
Translating the window to a local working frame near the base is exact by group invariance and updates the arrival
Jacobian via W_0 Ad_G^{-1}.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from legged_estimation.lie import so3
from legged_estimation.models.hartley import state as hs
from legged_estimation.models.hartley.process import propagate
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, SlipNoise
from legged_estimation.problems.arrays import WindowArrays
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.elimination import eliminate_first
from legged_estimation.problems.hartley.factors import (KINEMATIC_LINEARIZATIONS, FrozenContact, Kinematic, Transition,
                                                        arrival_residual, base_and_contacts, freeze, kinematic_factor,
                                                        kinematic_residual, restrict, transition_factor,
                                                        transition_residual)
from legged_estimation.problems.protocol import FactorBlock
from legged_estimation.problems.whitening import whitener


def add_contacts(x: hs.State, y: np.ndarray, legs: Sequence[int]) -> hs.State:
    r"""
    Appends newly touched-down contacts to state x at world positions \hat p_b + \hat R_WB y_i.
    Args:
        - x: Hartley state before augmentation
        - y: body-frame contact positions of all M robot contacts in m, shape (M, 3)
        - legs: robot contact indices to append in order
    Returns:
        - x_aug: augmented Hartley State
    """
    legs = [int(i) for i in legs]
    feet = np.vstack([np.reshape(x.feet, (-1, 3)), *[x.p + x.R_WB @ y[i] for i in legs]])
    return hs.State(R_WB=x.R_WB, v=x.v, p=x.p, feet=feet.reshape(-1, 3), legs=(*x.legs, *legs), b_w=x.b_w, b_a=x.b_a)


@dataclass(frozen=True)
class HartleyWindow:
    """Immutable chain of variable-contact Hartley states with anchor-frozen arrival, transitions, and kinematics."""

    nodes: tuple[hs.State, ...]
    arrival: SqrtArrival
    trans: tuple[Transition, ...] = ()
    kin: tuple[Kinematic | None, ...] = ()
    kinematic_linearization: str = "current"

    family = "hartley"
    has_cost = False

    def __post_init__(self) -> None:
        if self.kinematic_linearization not in KINEMATIC_LINEARIZATIONS:
            raise ValueError(f"kinematic_linearization must be one of {KINEMATIC_LINEARIZATIONS}, got "
                             f"{self.kinematic_linearization!r}")

    @property
    def tangent_dims(self) -> list[int]:
        return [hs.dim(x.m) for x in self.nodes]

    def _blocks(self, j: int) -> list[FactorBlock]:
        out = []
        if j < len(self.trans):
            e, A0, A1 = transition_residual(self.trans[j], self.nodes[j], self.nodes[j + 1])
            out.append(FactorBlock("transition", (j, j + 1), e, (A0, A1)))
        f = self.kin[j]
        if f is not None and f.legs:
            e, J = kinematic_residual(f, self.nodes[j])
            out.append(FactorBlock("kinematic", (j,), e, (J,)))
        return out

    def linearize(self) -> list[FactorBlock]:
        """
        Evaluates all whitened factors (arrival, transitions, kinematics) at the current node states.
        Returns:
            - blocks: ordered list of FactorBlock instances
        """
        e, J = arrival_residual(self.arrival, self.nodes[0])
        out = [FactorBlock("arrival", (0,), e, (J,))]
        blocks = [b for j in range(len(self.nodes)) for b in self._blocks(j)]
        order = {"transition": 0, "kinematic": 1}
        return out + sorted(blocks, key=lambda b: order[b.kind])

    def retract(self, increments: list[np.ndarray]) -> HartleyWindow:
        """
        Retracts every node state by its left tangent increment via boxplus.
        Args:
            - increments: per-node left tangent increments, each shape (15 + 3 * m_j,)
        Returns:
            - window: updated HartleyWindow
        """
        return replace(self, nodes=tuple(hs.boxplus(x, d) for x, d in zip(self.nodes, increments, strict=True)))

    def boxminus(self, other: HartleyWindow) -> list[np.ndarray]:
        """
        Computes per-node left tangent differences relative to another HartleyWindow with matching contacts.
        Args:
            - other: reference HartleyWindow
        Returns:
            - diffs: per-node left tangent difference vectors, each shape (15 + 3 * m_j,)
        """
        return [hs.boxminus(a, b) for a, b in zip(self.nodes, other.nodes, strict=True)]

    def cost(self) -> float:
        """
        Raises ValueError because Hartley's anchor-frozen arrival has no scalar objective (has_cost is False).
        Raises:
            - ValueError: always raised for HartleyWindow
        """
        raise ValueError("Hartley's window is not a cost's: its arrival keeps the Jacobian at the anchor")

    def unobservable_directions(self) -> np.ndarray:
        """
        Stacks constant per-node unobservable subspace matrices U(m_j) across all window nodes.
        Returns:
            - U: stacked unobservable directions matrix, shape (sum_j (15 + 3 * m_j), 4)
        """
        return np.vstack([hs.U_matrix(x.m) for x in self.nodes])

    def normalized(self) -> HartleyWindow:
        """
        Projects all node attitudes onto SO(3).
        Returns:
            - window: normalized HartleyWindow
        """
        return replace(self, nodes=tuple(replace(x, R_WB=so3.project(x.R_WB)) for x in self.nodes))

    def translate(self, t: np.ndarray) -> HartleyWindow:
        r"""
        Applies an exact invariance-preserving world translation t across nodes, frozen linearizations, and arrival
        Jacobian W_0 Ad_G^{-1}.
        Args:
            - t: world translation vector in m, shape (3,)
        Returns:
            - window: translated HartleyWindow
        """
        a = self.arrival
        n = hs.dim(a.anchor.m)
        J = np.zeros((len(a.c0), n))
        J[:, a.S0] = a.W0
        J = J @ hs.adjoint_translation(-t, a.anchor.m)
        kin = tuple(None if f is None else replace(f,
                                                   frozen=tuple(replace(c,
                                                                        x_lin=hs.translate(c.x_lin,
                                                                                           t)) for c in f.frozen))
                    for f in self.kin)
        return replace(self, nodes=tuple(hs.translate(x, t) for x in self.nodes),
                       arrival=SqrtArrival(hs.translate(a.anchor, t), J[:, a.S0], a.S0, a.c0), kin=kin)

    def marginalize_oldest(self) -> HartleyWindow:
        """
        Marginalizes the oldest state into a new arrival factor anchored at node 1 over persistent base, contact, and
        bias columns.
        Returns:
            - window: shortened HartleyWindow
        """
        if len(self.nodes) < 2:
            raise ValueError("Nothing to marginalize into.")
        x1, t = self.nodes[1], self.trans[0]
        e, J = arrival_residual(self.arrival, self.nodes[0])
        blocks = [FactorBlock("arrival", (0,), e, (J,)), *self._blocks(0)]
        keep = sorted([*base_and_contacts(x1, t.legs), *range(hs.BASE + 3 * x1.m, hs.BASE + 6 + 3 * x1.m)])
        W0, c0 = eliminate_first(blocks, self.tangent_dims[0], keep)
        return replace(self, nodes=self.nodes[1:], arrival=SqrtArrival(x1, W0, np.array(keep), c0),
                       trans=self.trans[1:], kin=self.kin[1:])

    def to_arrays(self) -> WindowArrays:
        """
        Serializes the window into flat WindowArrays for native/solver back-ends.
        Returns:
            - arrays: WindowArrays representation
        """
        a = self.arrival
        return WindowArrays(
            family=self.family, states=[x.pack() for x in self.nodes], legs=[x.legs for x in self.nodes],
            anchor=a.anchor.pack(), anchor_legs=a.anchor.legs, W0=a.W0, S0=a.S0, c0=a.c0,
            kinematic_linearization=self.kinematic_linearization,
            imu=[(t.a, t.w, t.dt) for t in self.trans], transition_legs=[t.legs for t in self.trans],
            W_transition=[t.W for t in self.trans],
            y=[None if f is None else f.y for f in self.kin],
            measured=[None if f is None else f.legs for f in self.kin],
            placed=[None if f is None else f.placed for f in self.kin],
            W_kinematic=[None if f is None else f.W for f in self.kin],
            frozen=[None if f is None else [(c.leg, c.e0, c.J0, c.x_lin.pack(),
                                             c.x_lin.legs) for c in f.frozen] for f in self.kin])


def transition_whitener(W_base: np.ndarray, w_feet: list[float], m: int) -> np.ndarray:
    """
    Assembles a full transition whitener matrix from its 15x15 base-and-bias block and isotropic per-contact weights.
    Args:
        - W_base: base-and-bias whitener block, shape (15, 15)
        - w_feet: list of m isotropic scalar contact whiteners
        - m: number of persistent contacts in the transition
    Returns:
        - W: assembled transition whitener matrix, shape (15 + 3 * m, 15 + 3 * m)
    """
    full = np.zeros((hs.dim(m), hs.dim(m)))
    base = hs.base_index(m)
    full[np.ix_(base, base)] = W_base
    feet = np.setdiff1d(np.arange(hs.dim(m)), base)
    full[feet, feet] = np.repeat(np.asarray(w_feet, dtype=float), 3)
    return full


def window_from_arrays(a: WindowArrays) -> HartleyWindow:
    """
    Reconstructs a HartleyWindow from its WindowArrays serialization.
    Args:
        - a: WindowArrays serialization of a Hartley window
    Returns:
        - window: reconstructed HartleyWindow
    """
    kin = []
    for y, measured, placed, W, frozen in zip(a.y, a.measured, a.placed, a.W_kinematic, a.frozen, strict=True):
        if measured is None:
            kin.append(None)
            continue
        kin.append(Kinematic(y, tuple(measured), W, tuple(placed),
                             tuple(FrozenContact(leg, e0, J0, hs.State.unpack(z, legs)) for leg, e0, J0, z,
                                   legs in frozen)))
    trans = [Transition(i[0], i[1], i[2], tuple(legs), W) for i, legs,
             W in zip(a.imu, a.transition_legs, a.W_transition,
                                                                                 strict=True)]
    return HartleyWindow(nodes=tuple(hs.State.unpack(z, legs) for z, legs in zip(a.states, a.legs, strict=True)),
                         arrival=SqrtArrival(hs.State.unpack(a.anchor, a.anchor_legs), a.W0, a.S0, a.c0),
                         trans=tuple(trans),
                         kin=tuple(kin), kinematic_linearization=a.kinematic_linearization)


def first_window(x0: hs.State, P0: np.ndarray, kinematic_linearization: str = "current") -> HartleyWindow:
    """
    Initializes a single-node HartleyWindow from a 15D base-and-bias prior before contact placement.
    Args:
        - x0: contact-free prior mean state (m == 0)
        - P0: prior covariance in left-increment coordinates, shape (15, 15)
        - kinematic_linearization: kinematic linearization mode ("current" or "step_prior")
    Returns:
        - window: single-node HartleyWindow before initial contact placement
    """
    if x0.m:
        raise ValueError(f"the prior holds contacts {x0.legs}: it covers the base and the biases, and the first "
                         "sample places the contacts")
    return HartleyWindow(nodes=(x0,), arrival=SqrtArrival(x0, whitener(P0), np.arange(15), np.zeros(15)), kin=(None,),
                         kinematic_linearization=kinematic_linearization)


def place_first(window: HartleyWindow, y: np.ndarray, J: np.ndarray, legs: Sequence[int],
                noise: KinematicNoise) -> HartleyWindow:
    """
    Places initial stance contacts on the first window node via forward kinematics without adding prior information on
    their columns.
    Args:
        - window: single-node initial HartleyWindow
        - y: body-frame contact positions of all M robot contacts in m, shape (M, 3)
        - J: contact joint Jacobians in m/rad, shape (M, 3, n)
        - legs: ascending robot contact indices to place
        - noise: per-sample kinematic noise variances
    Returns:
        - window: initial HartleyWindow with placed contacts and kinematic factor
    """
    x0 = add_contacts(window.nodes[0], y, legs)
    a = window.arrival
    S0 = np.array([*range(hs.BASE), *range(hs.BASE + 3 * x0.m, hs.BASE + 6 + 3 * x0.m)])
    f = kinematic_factor(y, J, sorted(x0.legs), noise, placed=x0.legs)
    return replace(window, nodes=(x0,), arrival=SqrtArrival(x0, a.W0, S0, a.c0), kin=(f,))


def _check_events(x_k: hs.State, kept: tuple[int, ...], gone: set[int], correct: Sequence[int], add: Sequence[int],
                  contacts: int) -> None:
    for i in (*gone, *correct, *add):
        if not 0 <= int(i) < contacts:
            raise ValueError(f"contact {int(i)} is outside the robot's {contacts} contacts")
    for i in gone:
        if i not in x_k.legs:
            raise ValueError(f"contact {i} is removed but not in the state, which holds {x_k.legs}")
    for i in correct:
        if int(i) not in kept:
            raise ValueError(f"contact {int(i)} is corrected but does not stay in the state, which keeps {kept}")
    for i in add:
        if int(i) in kept:
            raise ValueError(f"contact {int(i)} is added but stays in the state, which keeps {kept}")


def append(window: HartleyWindow, interval: Interval, y: np.ndarray, J: np.ndarray, correct: Sequence[int],
           remove: Sequence[int], add: Sequence[int], imu: ImuNoise, slip: SlipNoise,
           kinematics: KinematicNoise) -> HartleyWindow:
    r"""
    Propagates persistent contacts across interval, places newly added contacts via kinematics, and appends transition
    and kinematic factors (freezing corrected contacts at the warm start under step_prior).
    Args:
        - window: current HartleyWindow
        - interval: IMU interval readings and optional slip scales
        - y: body-frame contact positions of all M robot contacts in m, shape (M, 3)
        - J: contact joint Jacobians in m/rad, shape (M, 3, n)
        - correct: robot contact indices staying in stance and corrected at this sample
        - remove: robot contact indices lifted off and dropped from the new state
        - add: robot contact indices newly touched down and placed at this sample
        - imu: continuous-time IMU noise densities
        - slip: slip noise parameters (stance density must be isotropic)
        - kinematics: per-sample kinematic noise variances
    Returns:
        - window: extended HartleyWindow
    """
    x_k = window.nodes[-1]
    gone = {int(i) for i in remove}
    kept = tuple(i for i in x_k.legs if i not in gone)
    _check_events(x_k, kept, gone, correct, add, len(y))
    t = transition_factor(x_k, kept, interval, imu, slip)
    new = add_contacts(propagate(restrict(x_k, kept), interval.a, interval.w, interval.dt), y, add)
    f = kinematic_factor(y, J, sorted({int(i) for i in correct} | {int(i) for i in add}), kinematics, placed=add)
    if window.kinematic_linearization == "step_prior":
        f = freeze(f, new)
    return replace(window, nodes=(*window.nodes, new), trans=(*window.trans, t), kin=(*window.kin, f))
