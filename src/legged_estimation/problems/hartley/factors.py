r"""
Factors of Hartley's sliding-window MHE with whiteners frozen at factor creation:

    r_j = Log(f_j(\pi X_j, b_j)^{-1} \pi X_{j+1}),  e^f_j = (r_j, b_{j+1} - b_j)
    e^y_{i,j} = y_{i,j} - R_j^\top (p_{c_i,j} - p_{b,j})
    e^0 = W_0 \xi_s[S_0] + c_0,  \xi_s = x_s \boxminus x^a  (Jacobian W_0 S_0 frozen at the anchor)

Under kinematic_linearization == "step_prior", corrected contacts retain their step-prior linear model
e_0 + J_0 (x \boxminus x_{lin}) so N = 0 reproduces the invariant EKF update identically.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass

import casadi as ca
import numpy as np

from legged_estimation.models.hartley import state as hs
from legged_estimation.models.hartley.process import transition_matrices
from legged_estimation.models.hartley.symbolic import build_residuals
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, SlipNoise, kinematic_covariance
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.symbolic import at_zero_increments, numeric
from legged_estimation.problems.whitening import whitener

KINEMATIC_LINEARIZATIONS = ("current", "step_prior")


@functools.cache
def _transition_function(m: int) -> ca.Function:
    return at_zero_increments(build_residuals(m).transition, (2, 3))


@functools.cache
def _kinematic_function(m: int) -> ca.Function:
    return at_zero_increments(build_residuals(m).kinematic, (1,))


def base_and_contacts(x: hs.State, legs: Sequence[int]) -> list[int]:
    """
    Returns tangent indices into x corresponding to (R, v, p) followed by the specified active robot contacts.
    Args:
        - x: Hartley state
        - legs: active robot contact indices in x
    Returns:
        - cols: list of tangent coordinate indices
    """
    return [*range(hs.BASE), *[hs.BASE + 3 * x.column(i) + r for i in legs for r in range(3)]]


def restrict(x: hs.State, legs: Sequence[int]) -> hs.State:
    r"""
    Projects state x onto \pi x containing the base, biases, and the specified subset of stance contacts.
    Args:
        - x: Hartley state containing all contacts in legs
        - legs: subset of active robot contact indices in target column order
    Returns:
        - x_sub: restricted Hartley State
    """
    legs = tuple(legs)
    if legs == x.legs:
        return x
    return hs.State(R_WB=x.R_WB, v=x.v, p=x.p, feet=np.reshape(x.feet[[x.column(i) for i in legs]], (-1, 3)), legs=legs,
                    b_w=x.b_w, b_a=x.b_a)


@dataclass(frozen=True)
class Transition:
    """IMU interval transition factor over shared stance contacts with frozen Van Loan whitener."""

    a: np.ndarray  # specific force held over the interval, B, m/s^2, shape (3,)
    w: np.ndarray  # angular rate held over the interval, B, rad/s, shape (3,)
    dt: float  # interval length, s
    legs: tuple[int, ...]  # robot contacts persistent across C_j and C_{j+1} (length m_t)
    W: np.ndarray  # lower-triangular whitener of (r, db), shape (15 + 3 * m_t, 15 + 3 * m_t)


@dataclass(frozen=True)
class FrozenContact:
    """Step-prior linearized kinematic residual model e_0 + J_0 (x boxminus x_lin) for one corrected contact."""

    leg: int  # robot contact index
    e0: np.ndarray  # residual at step prior x_lin, shape (3,)
    J0: np.ndarray  # Jacobian w.r.t. left increment at x_lin, shape (3, 15 + 3 * m)
    x_lin: hs.State  # step-prior linearization state


@dataclass(frozen=True)
class Kinematic:
    """Single-node kinematic measurement factor over measured stance contacts with stacked whitener."""

    y: np.ndarray  # body-frame contact points of all M robot contacts in m, shape (M, 3)
    legs: tuple[int, ...]  # ascending measured robot contact indices in the state (length k)
    W: np.ndarray  # lower-triangular whitener of stacked measurements, shape (3 * k, 3 * k)
    placed: tuple[int, ...] = ()  # contacts newly added at this node (never frozen)
    frozen: tuple[FrozenContact, ...] = ()  # frozen linear models under step_prior


def transition_factor(x_j: hs.State, legs: Sequence[int], interval: Interval, imu: ImuNoise,
                      slip: SlipNoise) -> Transition:
    r"""
    Constructs a transition factor over persistent stance legs with Van Loan whitener (Q^L)^{-1/2} frozen at x_j's bias.
    Args:
        - x_j: state estimate at the start of the interval
        - legs: persistent contact indices present in both end states
        - interval: IMU interval readings and optional slip scales
        - imu: continuous-time IMU noise densities
        - slip: slip noise parameters (stance density must be isotropic)
    Returns:
        - factor: Transition factor with frozen whitener
    """
    scale = None if interval.slip_scale is None else np.asarray(interval.slip_scale)[list(legs)]
    _, QL = transition_matrices(interval.w - x_j.b_w, interval.a - x_j.b_a, interval.dt, imu, slip, len(legs), scale)
    return Transition(np.asarray(interval.a, dtype=float), np.asarray(interval.w, dtype=float), float(interval.dt),
                      tuple(legs), whitener(QL))


def kinematic_factor(y: np.ndarray, J: np.ndarray, legs: Sequence[int], noise: KinematicNoise,
                     placed: Sequence[int] = ()) -> Kinematic:
    """
    Constructs a single-node kinematic factor with joint-correlated stacked whitener over measured contacts.
    Args:
        - y: body-frame contact positions of all M robot contacts in m, shape (M, 3)
        - J: contact joint Jacobians in m/rad, shape (M, 3, n)
        - legs: ascending measured robot contact indices (length k)
        - noise: per-sample kinematic noise variances
        - placed: robot contact indices newly added at this node
    Returns:
        - factor: Kinematic factor over k measured contacts
    """
    legs = tuple(int(i) for i in legs)
    W = whitener(kinematic_covariance(J[list(legs)], noise)) if legs else np.zeros((0, 0))
    return Kinematic(np.asarray(y, dtype=float), legs, W, tuple(int(i) for i in placed))


def freeze(f: Kinematic, x: hs.State) -> Kinematic:
    """
    Freezes non-placed measured contacts in f as linear residual models around warm-start state x (step_prior).
    Args:
        - f: kinematic factor to freeze
        - x: step-prior warm-start state
    Returns:
        - frozen_factor: Kinematic factor populated with FrozenContact linearizations
    """
    e_all, J_all = numeric(_kinematic_function(x.m), x.pack(), f.y[list(x.legs)].ravel())
    frozen = []
    for leg in f.legs:
        if leg in f.placed:
            continue
        rows = slice(3 * x.column(leg), 3 * x.column(leg) + 3)
        frozen.append(FrozenContact(leg, e_all[rows], J_all[rows], x))
    return Kinematic(f.y, f.legs, f.W, f.placed, tuple(frozen))


def transition_residual(t: Transition, x_j: hs.State, x_j1: hs.State) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates the whitened transition residual and Jacobians w.r.t. the left increments of x_j and x_{j+1}.
    Args:
        - t: transition factor over m_t persistent contacts
        - x_j: state at the start of the interval (m_j contacts)
        - x_j1: state at the end of the interval (m_{j+1} contacts)
    Returns:
        - e_w: whitened transition residual, shape (15 + 3 * m_t,)
        - J0: whitened Jacobian w.r.t. increment of x_j, shape (15 + 3 * m_t, 15 + 3 * m_j)
        - J1: whitened Jacobian w.r.t. increment of x_{j+1}, shape (15 + 3 * m_t, 15 + 3 * m_{j+1})
    """
    pj, pj1 = restrict(x_j, t.legs), restrict(x_j1, t.legs)
    e, J0, J1 = numeric(_transition_function(len(t.legs)), pj.pack(), pj1.pack(), t.a, t.w, t.dt)
    A0 = np.zeros((len(e), hs.dim(x_j.m)))
    A1 = np.zeros((len(e), hs.dim(x_j1.m)))
    A0[:, [*base_and_contacts(x_j, t.legs), *range(hs.BASE + 3 * x_j.m, hs.BASE + 6 + 3 * x_j.m)]] = J0
    A1[:, [*base_and_contacts(x_j1, t.legs), *range(hs.BASE + 3 * x_j1.m, hs.BASE + 6 + 3 * x_j1.m)]] = J1
    return t.W @ e, t.W @ A0, t.W @ A1


def kinematic_residual(f: Kinematic, x: hs.State) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluates the whitened kinematic residual and Jacobian w.r.t. the left increment of x.
    Args:
        - f: kinematic factor over k measured contacts
        - x: node state with m active contacts
    Returns:
        - e_w: whitened kinematic residual, shape (3 * k,)
        - J_w: whitened Jacobian w.r.t. increment of x, shape (3 * k, 15 + 3 * m)
    """
    e_all, J_all = numeric(_kinematic_function(x.m), x.pack(), f.y[list(x.legs)].ravel())
    frozen = {c.leg: c for c in f.frozen}
    e = np.zeros(3 * len(f.legs))
    J = np.zeros((3 * len(f.legs), hs.dim(x.m)))
    for r, leg in enumerate(f.legs):
        rows = slice(3 * r, 3 * r + 3)
        if leg in frozen:
            c = frozen[leg]
            e[rows], J[rows] = c.e0 + c.J0 @ hs.boxminus(x, c.x_lin), c.J0
        else:
            source = slice(3 * x.column(leg), 3 * x.column(leg) + 3)
            e[rows], J[rows] = e_all[source], J_all[source]
    return f.W @ e, f.W @ J


def arrival_residual(arrival: SqrtArrival, x: hs.State) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates the whitened arrival residual W_0 \xi[S_0] + c_0 and its anchor-frozen Jacobian W_0 S_0.
    Args:
        - arrival: square-root arrival factor
        - x: oldest window state with m active contacts
    Returns:
        - e_w: whitened arrival residual, shape (r,)
        - J_w: anchor-frozen arrival Jacobian w.r.t. increment of x, shape (r, 15 + 3 * m)
    """
    xi = hs.boxminus(x, arrival.anchor)
    J = np.zeros((len(arrival.c0), hs.dim(x.m)))
    J[:, arrival.S0] = arrival.W0
    return arrival.W0 @ xi[arrival.S0] + arrival.c0, J
