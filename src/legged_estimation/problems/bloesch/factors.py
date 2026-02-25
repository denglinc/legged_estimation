r"""
Factors of Bloesch's sliding-window MHE with whiteners frozen at factor creation:

    e^f_j: body-frame transition residual weighted by Q_B^{-1/2} at x_j when created
    e^y_{i,j} = y_{i,j} - R_j^\top (p_{c_i,j} - p_j): stacked over used contacts, weighted by R_y^{-1/2}
    e^0 = W_0 \xi + c_0: invariant arrival cost on 16 + 3 * m coordinates (\phi(x), p - p^a, \psi - \psi^a)

Every Jacobian and exact Hessian curvature block is evaluated by automatic differentiation of
models/bloesch/symbolic.py.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from legged_estimation.models.bloesch import state as bs
from legged_estimation.models.bloesch.process import Q_body, foot_densities
from legged_estimation.models.bloesch.symbolic import build_residuals
from legged_estimation.models.sensors import ImuNoise, Interval, KinematicNoise, SlipNoise, kinematic_covariance
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.symbolic import at_zero_increments, curvature_at_zero, numeric
from legged_estimation.problems.whitening import whitener

@functools.cache
def _functions(m: int) -> dict:
    res = build_residuals(m)
    return {"transition": at_zero_increments(res.transition, (2, 3)),
            "kinematic": at_zero_increments(res.kinematic, (1,)),
            "arrival": at_zero_increments(res.arrival, (1,))}


@functools.cache
def _curvatures(m: int) -> dict:
    res = build_residuals(m)
    return {"transition": curvature_at_zero(res.transition, (2, 3)),
            "kinematic": curvature_at_zero(res.kinematic, (1,)),
            "arrival": curvature_at_zero(res.arrival, (1,))}


@dataclass(frozen=True)
class Transition:
    """IMU interval transition factor holding held IMU readings and frozen body-frame whitener."""

    a: np.ndarray  # specific force held over the interval, B, m/s^2, shape (3,)
    w: np.ndarray  # angular rate held over the interval, B, rad/s, shape (3,)
    dt: float  # interval length, s
    W: np.ndarray  # lower-triangular whitener, shape (15 + 3 * m, 15 + 3 * m)


@dataclass(frozen=True)
class Kinematic:
    """Single-node kinematic measurement factor and stacked whitener over used contacts."""

    y: np.ndarray  # contact points in B, m, shape (m, 3)
    legs: tuple[int, ...]  # ascending contact indices used by this sample (length k)
    W: np.ndarray  # lower-triangular whitener of stacked measurements, shape (3 * k, 3 * k)


def transition_factor(x_j: bs.State, interval: Interval, imu: ImuNoise, slip: SlipNoise) -> Transition:
    r"""
    Constructs a transition factor with whitener Q_B^{-1/2} frozen at the current estimate x_j.
    Args:
        - x_j: state estimate at the start of the interval
        - interval: IMU interval readings, stance flags, and optional slip scales
        - imu: continuous-time IMU noise densities
        - slip: stance and swing contact slip noise densities
    Returns:
        - factor: Transition factor with frozen whitener
    """
    Q = Q_body(x_j, interval.w, interval.dt, imu, foot_densities(interval.stance, slip, interval.slip_scale))
    return Transition(np.asarray(interval.a, dtype=float), np.asarray(interval.w, dtype=float), float(interval.dt),
                      whitener(Q))


def kinematic_factor(y: np.ndarray, J: np.ndarray, use: np.ndarray, noise: KinematicNoise) -> Kinematic | None:
    """
    Constructs a single-node kinematic factor with joint-correlated stacked whitener over used contacts.
    Args:
        - y: contact positions in B, in m, shape (m, 3)
        - J: contact joint Jacobians in m/rad, shape (m, 3, n)
        - use: boolean mask of contacts used at this sample, shape (m,)
        - noise: per-sample kinematic noise variances
    Returns:
        - factor: Kinematic factor over k used contacts, or None if k == 0
    """
    if len(use) != len(y):
        raise ValueError(f"the use flags name {len(use)} contacts, the sample holds {len(y)}")
    legs = tuple(int(i) for i in np.flatnonzero(use))
    if not legs:
        return None
    return Kinematic(np.asarray(y, dtype=float), legs, whitener(kinematic_covariance(J[list(legs)], noise)))


def transition_residual(t: Transition, x_j: bs.State, x_j1: bs.State) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates the whitened transition residual and Jacobians w.r.t. the tangent increments of x_j and x_{j+1}.
    Args:
        - t: transition factor
        - x_j: state at the start of the interval
        - x_j1: state at the end of the interval
    Returns:
        - e_w: whitened transition residual, shape (15 + 3 * m,)
        - J0: whitened Jacobian w.r.t. increment of x_j, shape (15 + 3 * m, 15 + 3 * m)
        - J1: whitened Jacobian w.r.t. increment of x_{j+1}, shape (15 + 3 * m, 15 + 3 * m)
    """
    e, A0, A1 = numeric(_functions(x_j.m)["transition"], x_j.pack(), x_j1.pack(), t.a, t.w, t.dt)
    return t.W @ e, t.W @ A0, t.W @ A1


def kinematic_residual(f: Kinematic, x: bs.State) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluates the whitened kinematic residual and Jacobian w.r.t. the tangent increment of x.
    Args:
        - f: kinematic factor over k used contacts
        - x: node state with m contacts
    Returns:
        - e_w: whitened kinematic residual, shape (3 * k,)
        - J_w: whitened Jacobian w.r.t. increment of x, shape (3 * k, 15 + 3 * m)
    """
    e, J = numeric(_functions(x.m)["kinematic"], x.pack(), f.y.ravel())
    rows = [3 * i + r for i in f.legs for r in range(3)]
    return f.W @ e[rows], f.W @ J[rows]


def arrival_residual(arrival: SqrtArrival, x: bs.State) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Evaluates the whitened invariant arrival residual W_0 \xi + c_0 and its Jacobian w.r.t. the increment of x.
    Args:
        - arrival: square-root arrival factor
        - x: oldest window state with m contacts
    Returns:
        - e_w: whitened arrival residual, shape (r,)
        - J_w: whitened Jacobian w.r.t. increment of x, shape (r, 15 + 3 * m)
    """
    xi, J_xi = numeric(_functions(x.m)["arrival"], x.pack(), arrival.anchor.pack())
    return arrival.W0 @ xi + arrival.c0, arrival.W0 @ J_xi


def transition_curvature(t: Transition, x_j: bs.State, x_j1: bs.State, e: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the second-order Hessian curvature block d(J^\top W^\top e)/d\delta of a transition factor.
    Args:
        - t: transition factor
        - x_j: state at the start of the interval
        - x_j1: state at the end of the interval
        - e: whitened transition residual at (x_j, x_{j+1}), shape (15 + 3 * m,)
    Returns:
        - C: exact Hessian curvature on stacked (x_j, x_{j+1}) increments, shape (2 * (15 + 3 * m), 2 * (15 + 3 * m))
    """
    return numeric(_curvatures(x_j.m)["transition"], x_j.pack(), x_j1.pack(), t.a, t.w, t.dt, t.W.T @ e)[0]


def kinematic_curvature(f: Kinematic, x: bs.State, e: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the second-order Hessian curvature block d(J^\top W^\top e)/d\delta of a kinematic factor.
    Args:
        - f: kinematic factor over k used contacts
        - x: node state with m contacts
        - e: whitened kinematic residual at x, shape (3 * k,)
    Returns:
        - C: exact Hessian curvature on the increment of x, shape (15 + 3 * m, 15 + 3 * m)
    """
    lam = np.zeros(3 * x.m)
    lam[[3 * i + r for i in f.legs for r in range(3)]] = f.W.T @ e
    return numeric(_curvatures(x.m)["kinematic"], x.pack(), f.y.ravel(), lam)[0]


def arrival_curvature(arrival: SqrtArrival, x: bs.State, e: np.ndarray) -> np.ndarray:
    r"""
    Evaluates the second-order Hessian curvature block d(J^\top W_0^\top e)/d\delta of the arrival factor.
    Args:
        - arrival: square-root arrival factor
        - x: oldest window state with m contacts
        - e: whitened arrival residual at x, shape (r,)
    Returns:
        - C: exact Hessian curvature on the increment of x, shape (15 + 3 * m, 15 + 3 * m)
    """
    return numeric(_curvatures(x.m)["arrival"], x.pack(), arrival.anchor.pack(), arrival.W0.T @ e)[0]


def invariant_jacobian(x: bs.State) -> np.ndarray:
    r"""
    Evaluates the full-column-rank invariant arrival Jacobian \Xi = d\xi/d\delta at x_s = x^a = x.
    Args:
        - x: anchor state with m contacts
    Returns:
        - Xi: invariant arrival Jacobian, shape (16 + 3 * m, 15 + 3 * m)
    """
    return numeric(_functions(x.m)["arrival"], x.pack(), x.pack())[1]


def left_inverse(Xi: np.ndarray) -> np.ndarray:
    r"""
    Computes the Moore-Penrose pseudoinverse \Xi^\dagger = R_\Xi^{-1} Q_\Xi^\top satisfying \Xi^\dagger \Xi = I via QR.
    Args:
        - Xi: full-column-rank matrix with r >= n, shape (r, n)
    Returns:
        - Xi_pinv: Moore-Penrose left pseudoinverse, shape (n, r)
    """
    Q, R = np.linalg.qr(Xi)
    return solve_triangular(R, Q.T, lower=False)


def in_arrival_coordinates(W: np.ndarray, x: bs.State) -> np.ndarray:
    r"""
    Maps a tangent-space square-root information matrix W into invariant arrival coordinates W_0 = W \Xi^\dagger.
    Args:
        - W: square-root information on tangent increments at x, shape (r, 15 + 3 * m)
        - x: new arrival anchor state with m contacts
    Returns:
        - W0: arrival square-root information matrix, shape (r, 16 + 3 * m)
    """
    return W @ left_inverse(invariant_jacobian(x))
