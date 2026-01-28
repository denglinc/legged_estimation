r"""
Synthetic logs drawn directly from Bloesch's discrete-time model for exact estimator covariance calibration checks:

    x_{k+1} = f(x_k) \boxplus T_k e_k,  e_k ~ N(0, Q_B(x_k))
    y_{i,k} = h_i(x_k) + n_{y_i},  n_{y_i} ~ N(0, R_i),  R_i = diag(\sigma_{kin}^2 (1 + 0.2 i))

Stance contacts (under the interval AND rule) slip with the stance density while swing contacts follow a deterministic
swing trajectory. make_synthetic uses open-loop sinusoidal IMU inputs for short horizons; make_walking uses closed-loop
state feedback chosen prior to each interval's noise draw for long horizons.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.lie import so3
from legged_estimation.models.bloesch.measurement import h
from legged_estimation.models.bloesch.process import Q_body, T_matrix, foot_densities, propagate
from legged_estimation.models.bloesch.state import State, boxplus, dim, foot
from legged_estimation.models.sensors import (GRAVITY_W, ImuNoise, Inputs, KinematicNoise, SlipNoise,
                                              stance_on_intervals)
from legged_estimation.simulation.layout import (VIRTUAL_KINEMATICS, Layout, SyntheticConfig, load_synthetic,
                                                 virtual_jacobians)

B_A0 = np.array([0.05, -0.03, 0.08])  # initial ground-truth accelerometer bias in B, m/s^2
B_W0 = np.array([0.01, -0.005, 0.008])


@dataclass(frozen=True)
class SyntheticLog:
    """Synthetic Bloesch log pairing estimator inputs, ground-truth states, sampled initial prior, and noise models."""

    inputs: Inputs
    truth: list[State]
    x0: State  # initial estimate drawn from N(truth[0], P0)
    P0: np.ndarray  # initial prior covariance, shape (15 + 3 * m, 15 + 3 * m)
    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise  # virtual sensor noise parameters
    R_contacts: np.ndarray  # per-contact kinematic covariance in m^2, shape (m, 3, 3)


def trot(steps: int, phase: int, layout: Layout) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates alternating two-group trot contact flags per sample and AND-rule stance flags per interval.
    Args:
        - steps: number of IMU intervals
        - phase: samples per trot half-period
        - layout: contact geometry and trot grouping
    Returns:
        - contact: per-sample contact flags, shape (steps + 1, m)
        - stance: per-interval stance flags, shape (steps, m)
    """
    k = np.arange(steps + 1)
    contact = np.zeros((steps + 1, layout.m), dtype=bool)
    first = (k // phase) % 2 == 0
    for i in layout.trot[0]:
        contact[first, i] = True
    for i in layout.trot[1]:
        contact[~first, i] = True
    return contact, stance_on_intervals(contact)


def _draw_step(x: State, a: np.ndarray, w: np.ndarray, dt: float, stance: np.ndarray, imu: ImuNoise, slip: SlipNoise,
               rng: np.random.Generator) -> tuple[State, list[int]]:
    r"""
    Propagates ground-truth state x over one interval and injects body-frame noise from Q_B on non-swing coordinates.
    Args:
        - x: ground-truth state at the start of the interval
        - a: specific force reading in B, in m/s^2, shape (3,)
        - w: angular rate reading in B, in rad/s, shape (3,)
        - dt: interval duration in s
        - stance: interval stance mask, shape (m,)
        - imu: continuous-time IMU noise densities
        - slip: contact slip noise densities
        - rng: NumPy random generator
    Returns:
        - x_next: propagated State with process noise applied to base, biases, and stance contacts
        - swing: list of swing contact indices on this interval
    """
    m = x.m
    swing = [i for i in range(m) if not stance[i]]
    keep = [r for r in range(dim(m)) if not any(foot(i).start <= r < foot(i).stop for i in swing)]
    QB = Q_body(x, w, dt, imu, foot_densities(stance, slip))
    e = np.zeros(dim(m))
    e[keep] = np.linalg.cholesky(QB[np.ix_(keep, keep)]) @ rng.normal(size=len(keep))
    return boxplus(propagate(x, a, w, dt), T_matrix(x.R_WB, m) @ e), swing


def _finish(truth: list[State], a: np.ndarray, w: np.ndarray, contact: np.ndarray, layout: Layout, dt: float,
            rng: np.random.Generator, cfg: SyntheticConfig) -> SyntheticLog:
    """
    Samples noisy kinematic observations and an initial prior draw around truth[0], assembling a SyntheticLog.
    Args:
        - truth: ground-truth state sequence of length steps + 1
        - a: interval specific force readings in B, shape (steps, 3)
        - w: interval angular rate readings in B, shape (steps, 3)
        - contact: per-sample contact flags, shape (steps + 1, m)
        - layout: contact layout
        - dt: interval duration in s
        - rng: NumPy random generator
        - cfg: synthetic noise and prior configuration
    Returns:
        - log: assembled SyntheticLog
    """
    m = layout.m
    R_leg = np.array([np.diag(cfg.bloesch_kin * (1.0 + 0.2 * i)) for i in range(m)])  # (m, 3, 3)
    y = np.stack([h(s) + np.stack([np.linalg.cholesky(R_leg[i]) @ rng.normal(size=3) for i in range(m)])
                  for s in truth])  # (steps + 1, m, 3)
    v = cfg.bloesch_prior_variance
    P0 = np.diag(np.concatenate([np.full(3, v["p"]), np.full(3, v["v"]), np.full(3, v["theta"]),
                                 np.full(3 * m, v["contact"]), np.full(3, v["b_a"]), np.full(3, v["b_w"])]))
    x0 = boxplus(truth[0], np.linalg.cholesky(P0) @ rng.normal(size=dim(m)))
    steps = len(a)
    J = np.repeat(virtual_jacobians(R_leg)[None], steps + 1, axis=0)  # (steps + 1, m, 3, 3 * m)
    stance = stance_on_intervals(contact)
    inputs = Inputs(dt=dt, a=a, w=w, y=y, J=J, contact=contact, stance=stance,
                    kin_use=np.ones((steps + 1, m), dtype=bool), imu_stale=np.zeros(steps + 1, dtype=bool),
                    joint_stale=np.zeros(steps + 1, dtype=bool), contacts=layout.contacts, kinds=("point",) * m)
    return SyntheticLog(inputs=inputs, truth=truth, x0=x0, P0=P0, imu=cfg.bloesch_imu, slip=cfg.bloesch_slip,
                        kinematics=VIRTUAL_KINEMATICS, R_contacts=R_leg)


def make_synthetic(steps: int = 400, seed: int = 0, layout: str = "quadruped", dt: float = 0.005,
                   phase: int = 10) -> SyntheticLog:
    """
    Draws a short-horizon synthetic Bloesch log driven by fixed open-loop sinusoidal IMU inputs.
    Args:
        - steps: number of IMU intervals K
        - seed: random generator seed
        - layout: layout name in configs/simulation/synthetic.yaml
        - dt: interval duration in s
        - phase: samples per trot contact phase
    Returns:
        - log: sampled SyntheticLog
    """
    cfg = load_synthetic()
    lay = cfg.layouts[layout]
    rng = np.random.default_rng(seed)
    R0 = so3.exp(np.array([0.05, -0.04, rng.uniform(-np.pi, np.pi)]))
    p0 = np.array([0.0, 0.0, 0.5])
    x = State(p=p0, v=np.array([0.4, 0.1, 0.0]), R_WB=R0, feet=p0 + lay.hips @ R0.T, b_a=B_A0.copy(),
              b_w=B_W0.copy())
    contact, stance = trot(steps, phase, lay)
    j = np.arange(steps)
    a = np.stack([0.3 * np.sin(0.2 * j), 0.4 * np.cos(0.15 * j), 9.81 + 0.5 * np.sin(0.3 * j)], 1)
    w = np.stack([0.6 * np.sin(0.1 * j), -0.5 * np.cos(0.12 * j), np.full(steps, 0.9)], 1)
    truth = [x]
    for n in range(steps):
        nxt, swing = _draw_step(x, a[n], w[n], dt, stance[n], cfg.bloesch_imu, cfg.bloesch_slip, rng)
        feet = nxt.feet.copy()
        for i in swing:  # a real swing: forward, and up then down within the phase
            up = 1.0 if (n % phase) < phase // 2 else -1.0
            feet[i] += dt * np.array([0.6, 0.0, 0.4 * up])
        x = State(nxt.p, nxt.v, nxt.R_WB, feet, nxt.b_a, nxt.b_w)
        truth.append(x)
    return _finish(truth, a, w, contact, lay, dt, rng, cfg)


def make_walking(steps: int = 4000, seed: int = 0, layout: str = "quadruped", dt: float = 0.005,
                 phase: int = 20) -> SyntheticLog:
    """
    Draws a long-horizon synthetic Bloesch walking log using causal feedback IMU commands and Raibert foot placement.
    Note: IMU inputs are chosen from truth[n] before drawing interval n's process noise, preserving exact model draws.
    Args:
        - steps: number of IMU intervals K
        - seed: random generator seed
        - layout: layout name in configs/simulation/synthetic.yaml
        - dt: interval duration in s
        - phase: samples per trot contact phase
    Returns:
        - log: sampled SyntheticLog
    """
    cfg = load_synthetic()
    lay = cfg.layouts[layout]
    rng = np.random.default_rng(seed)
    R0 = so3.exp(np.array([0.03, -0.02, rng.uniform(-np.pi, np.pi)]))
    p0 = np.array([0.0, 0.0, 0.45])
    feet = p0 + lay.hips @ R0.T
    feet[:, 2] = 0.0
    x = State(p=p0, v=R0 @ np.array([0.4, 0.0, 0.0]), R_WB=R0, feet=feet, b_a=B_A0.copy(), b_w=B_W0.copy())
    contact, stance = trot(steps, phase, lay)
    e_z = np.array([0.0, 0.0, 1.0])
    a, w, truth = np.zeros((steps, 3)), np.zeros((steps, 3)), [x]
    for n in range(steps):
        t = n * dt
        heading = np.array([x.R_WB[0, 0], x.R_WB[1, 0], 0.0])
        v_ref = 0.4 * heading / np.linalg.norm(heading) + np.array(
            [0.15 * np.sin(2.1 * t), 0.15 * np.cos(1.7 * t), 0.05 * np.sin(3.3 * t)])
        a_w = 2.0 * (v_ref - x.v) + 4.0 * (0.45 - x.p[2]) * e_z + np.array(
            [0.5 * np.sin(5.0 * t), 0.5 * np.cos(4.3 * t), 0.8 * np.sin(6.1 * t)])
        a[n] = x.R_WB.T @ (a_w - GRAVITY_W) + x.b_a
        omega = -2.0 * np.cross(x.R_WB.T @ e_z, e_z) + np.array([0.4 * np.sin(3.0 * t), 0.4 * np.cos(2.5 * t), 0.3])
        w[n] = omega + x.b_w
        nxt, swing = _draw_step(x, a[n], w[n], dt, stance[n], cfg.bloesch_imu, cfg.bloesch_slip, rng)
        feet = nxt.feet.copy()
        left = phase - (n + 1) % phase  # samples left in this phase
        for i in swing:  # towards the touchdown point under the hip (Raibert), with an 8 cm lift
            target = nxt.p + nxt.R_WB @ lay.hips[i] + nxt.v * phase * dt / 2
            feet[i, :2] += (target[:2] - feet[i, :2]) / left
            feet[i, 2] = 0.08 * np.sin(np.pi * ((n + 1) % phase) / phase)
        x = State(nxt.p, nxt.v, nxt.R_WB, feet, nxt.b_a, nxt.b_w)
        truth.append(x)
    return _finish(truth, a, w, contact, lay, dt, rng, cfg)
