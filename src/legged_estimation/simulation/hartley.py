r"""
Synthetic logs drawn directly from Hartley's discrete-time SE_{2+m}(3) model for exact invariant-estimator covariance
checks:

    X_{k+1} = f_k(X_k) Exp(r_k),  \theta_{k+1} = \theta_k + \Delta\theta_k,  (r_k, \Delta\theta_k) ~ N(0, Q^L_k)
    y_{i,k} = R_k^\top (p_{c_i,k} - p_k) + n_{y_i},  n_{y_i} ~ N(0, R_i)

Defaults test world-origin lever arms (5 to 20 m start offset with random yaw), anisotropic accelerometer noise in B,
isotropic stance slip noise, rotated non-diagonal per-contact kinematic covariances, and continuous turning.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from legged_estimation.lie import sek3, so3
from legged_estimation.models.bloesch.state import State as Full
from legged_estimation.models.hartley.process import propagate, transition_matrices
from legged_estimation.models.hartley.state import BASE, State, boxplus, dim
from legged_estimation.models.sensors import (GRAVITY_W, ImuNoise, Inputs, KinematicNoise, SlipNoise, kinematic_use,
                                              stance_on_intervals)
from legged_estimation.simulation.bloesch import B_A0, B_W0
from legged_estimation.simulation.layout import VIRTUAL_KINEMATICS, Layout, load_synthetic, virtual_jacobians

PATTERNS = ("trot", "walk", "four", "static")


@dataclass(frozen=True)
class HartleyLog:
    """Synthetic Hartley log pairing inputs, full ground-truth states, base-and-bias prior, and noise draws."""

    inputs: Inputs
    truth: list[Full]
    x0: State  # initial base-and-bias estimate with truth[0] = Exp(delta) x0, delta ~ N(0, P0)
    P0: np.ndarray  # initial prior covariance on (R, v, p, b_w, b_a), shape (15, 15)
    imu: ImuNoise
    slip: SlipNoise
    kinematics: KinematicNoise  # virtual sensor noise parameters
    R_contacts: np.ndarray  # per-contact kinematic covariance in m^2, shape (m, 3, 3)
    draws: list[np.ndarray] = field(default_factory=list)  # interval noise draws (r_k, db_k), shape (15 + 3 * m_k,)
    true_contact: np.ndarray | None = None  # ground-truth contact schedule, shape (K + 1, m)


def schedule(pattern: str, steps: int, phase: int, layout: Layout) -> np.ndarray:
    """
    Generates a boolean ground-truth contact schedule for the requested gait pattern.
    Args:
        - pattern: gait pattern in ("trot", "walk", "four", "static")
        - steps: number of IMU intervals
        - phase: samples per gait phase
        - layout: contact layout and trot grouping
    Returns:
        - C: ground-truth contact schedule, shape (steps + 1, m)
    """
    if pattern not in PATTERNS:
        raise ValueError(f"unknown pattern {pattern!r}, one of {PATTERNS}")
    k = np.arange(steps + 1)
    C = np.ones((steps + 1, layout.m), dtype=bool)
    if pattern == "trot":
        first = (k // phase) % 2 == 0
        C[:] = False
        for i in layout.trot[0]:
            C[first, i] = True
        for i in layout.trot[1]:
            C[~first, i] = True
    elif pattern == "walk":
        order = (*layout.trot[0], *layout.trot[1])
        quarter = (k // phase) % len(order)
        for slot, leg in enumerate(order):
            C[quarter == slot, leg] = False
    return C


def make_hartley(steps: int = 400, seed: int = 0, layout: str = "quadruped", dt: float = 0.005,
                 pattern: str = "trot", phase: int = 20, dropouts: int = 0, flags: int = 0, stale_rate: float = 0.0,
                 offset: bool = True, imu: ImuNoise | None = None, slip: SlipNoise | None = None,
                 sigma2_kin: np.ndarray | None = None) -> HartleyLog:
    """
    Draws a synthetic log from Hartley's discrete-time SE_{2+m}(3) model with optional contact artifacts and stale
    joint samples.
    Args:
        - steps: number of IMU intervals K
        - seed: random generator seed
        - layout: layout name in configs/simulation/synthetic.yaml
        - dt: interval duration in s
        - pattern: gait pattern in ("trot", "walk", "four", "static")
        - phase: samples per gait phase
        - dropouts: number of single-sample false-negative contact dropouts injected inside stances
        - flags: number of single-sample false-positive contact flags injected inside swings
        - stale_rate: probability in [0, 1) that a joint sample repeats the preceding sample
        - offset: whether to offset initial position 5-20 m from the world origin with random yaw
        - imu: optional IMU noise override, or None for config default
        - slip: optional slip noise override (isotropic stance), or None for config default
        - sigma2_kin: optional unrotated contact-0 kinematic variance override in m^2, shape (3,), or None
    Returns:
        - log: sampled HartleyLog
    """
    cfg = load_synthetic()
    if layout not in cfg.layouts:
        raise ValueError(f"no layout {layout!r} in configs/simulation/synthetic.yaml, only {tuple(cfg.layouts)}")
    lay = cfg.layouts[layout]
    m = lay.m
    imu = cfg.hartley_imu if imu is None else imu
    slip = cfg.hartley_slip if slip is None else slip
    sigma2_kin = cfg.hartley_kin if sigma2_kin is None else sigma2_kin
    rng = np.random.default_rng(seed)
    true_C = schedule(pattern, steps, phase, lay)
    contact = _with_artifacts(true_C, dropouts, flags, rng)
    still = pattern == "static"
    yaw = rng.uniform(-np.pi, np.pi)
    R0 = so3.exp(np.array([0.03, -0.02, 0.0])) @ so3.exp(np.array([0.0, 0.0, yaw]))
    p0 = np.array([0.0, 0.0, 0.45])
    if offset:
        ang = rng.uniform(-np.pi, np.pi)
        p0[:2] = rng.uniform(5.0, 20.0) * np.array([np.cos(ang), np.sin(ang)])
    feet = p0 + lay.hips @ R0.T
    feet[:, 2] = 0.0
    v0 = np.zeros(3) if still else R0 @ np.array([0.4, 0.0, 0.0])
    x = Full(p=p0, v=v0, R_WB=R0, feet=feet, b_a=B_A0.copy(), b_w=B_W0.copy())
    e_z = np.array([0.0, 0.0, 1.0])
    a, w, truth, draws = np.zeros((steps, 3)), np.zeros((steps, 3)), [x], []
    for n in range(steps):
        t = n * dt
        if still:
            a_w = -2.0 * x.v + 4.0 * (p0 - x.p)
            omega = -2.0 * np.cross(x.R_WB.T @ e_z, e_z)
        else:
            heading = np.array([x.R_WB[0, 0], x.R_WB[1, 0], 0.0])
            v_ref = 0.4 * heading / np.linalg.norm(heading) + np.array(
                [0.15 * np.sin(2.1 * t), 0.15 * np.cos(1.7 * t), 0.05 * np.sin(3.3 * t)])
            a_w = 2.0 * (v_ref - x.v) + 4.0 * (0.45 - x.p[2]) * e_z + np.array(
                [0.5 * np.sin(5.0 * t), 0.5 * np.cos(4.3 * t), 0.8 * np.sin(6.1 * t)])
            omega = -2.0 * np.cross(x.R_WB.T @ e_z, e_z) + np.array([0.4 * np.sin(3.0 * t), 0.4 * np.cos(2.5 * t), 0.3])
        a[n] = x.R_WB.T @ (a_w - GRAVITY_W) + x.b_a
        w[n] = omega + x.b_w
        stance = contact[n] & contact[n + 1]
        x, draw = _draw_step(x, a[n], w[n], dt, stance, imu, slip, rng)
        draws.append(draw)
        feet = x.feet.copy()
        for i in range(m):
            if not stance[i] and not (true_C[n, i] and true_C[n + 1, i]):
                feet[i] = _swing(feet[i], x, i, n, true_C, dt, phase, lay)
        x = Full(x.p, x.v, x.R_WB, feet, x.b_a, x.b_w)
        truth.append(x)
    y, R_leg, joint_stale = _measure(truth, lay, sigma2_kin, stale_rate, rng)
    x0, P0 = _prior(truth[0], cfg.hartley_prior_std, rng)
    J = np.repeat(virtual_jacobians(R_leg)[None], steps + 1, axis=0)
    stance_k = stance_on_intervals(contact)
    inputs = Inputs(dt=dt, a=a, w=w, y=y, J=J, contact=contact, stance=stance_k,
                    kin_use=kinematic_use(contact, joint_stale), imu_stale=np.zeros(steps + 1, dtype=bool),
                    joint_stale=joint_stale, contacts=lay.contacts, kinds=("point",) * m)
    return HartleyLog(inputs=inputs, truth=truth, x0=x0, P0=P0, imu=imu, slip=slip,
                      kinematics=VIRTUAL_KINEMATICS, R_contacts=R_leg, draws=draws, true_contact=true_C)


def stale_at_touchdowns(log: HartleyLog, n: int) -> HartleyLog:
    """
    Marks up to n touchdown samples stale (repeating y and J from sample k - 1) to exercise deferred contact addition.
    Args:
        - log: input HartleyLog
        - n: maximum number of touchdown samples to mark stale
    Returns:
        - out: HartleyLog with modified joint_stale, kin_use, y, and J
    """
    inp = log.inputs
    C = inp.contact
    td = [k for k in range(2, len(C) - 2) if (C[k] & ~C[k - 1] & C[k + 1]).any() and not inp.joint_stale[k - 1]]
    y, J, stale = inp.y.copy(), inp.J.copy(), inp.joint_stale.copy()
    for k in td[1 : 1 + 2 * n : 2]:
        y[k], J[k], stale[k] = y[k - 1], J[k - 1], True
    inputs = replace(inp, y=y, J=J, joint_stale=stale, kin_use=kinematic_use(inp.contact, stale))
    return replace(log, inputs=inputs)


def _with_artifacts(true_C: np.ndarray, dropouts: int, flags: int, rng: np.random.Generator) -> np.ndarray:
    """
    Injects single-sample false-negative dropouts inside stances and false-positive flags inside swings.
    Args:
        - true_C: ground-truth contact schedule, shape (K + 1, m)
        - dropouts: number of single-sample stance dropouts
        - flags: number of single-sample swing false positives
        - rng: NumPy random generator
    Returns:
        - C: reported contact flags, shape (K + 1, m)
    """
    C = true_C.copy()
    steps, m = len(C) - 1, C.shape[1]
    inner = [(k, i) for k in range(2, steps - 1) for i in range(m)]
    stance_inner = [(k, i) for k, i in inner if true_C[k - 2 : k + 3, i].all()]
    swing_inner = [(k, i) for k, i in inner if not true_C[k - 2 : k + 3, i].any()]
    for pool, n, value in ((stance_inner, dropouts, False), (swing_inner, flags, True)):
        if n > len(pool):
            raise ValueError(f"asked for {n} artifacts, only {len(pool)} places")
        for j in rng.choice(len(pool), size=n, replace=False):
            k, i = pool[j]
            C[k, i] = value
    return C


def _draw_step(x: Full, a: np.ndarray, w: np.ndarray, dt: float, stance: np.ndarray, imu: ImuNoise, slip: SlipNoise,
               rng: np.random.Generator) -> tuple[Full, np.ndarray]:
    r"""
    Propagates ground-truth state x via X_{k+1} = f_k(X_k) Exp(r) and \theta_{k+1} = \theta_k + \Delta\theta over active
    stance contacts.
    Args:
        - x: full ground-truth state at the start of the interval
        - a: specific force reading in B, in m/s^2, shape (3,)
        - w: angular rate reading in B, in rad/s, shape (3,)
        - dt: interval duration in s
        - stance: interval stance mask, shape (m,)
        - imu: continuous-time IMU noise densities
        - slip: slip noise parameters
        - rng: NumPy random generator
    Returns:
        - x_next: updated full ground-truth State
        - draw: sampled body-frame process noise (r, \Delta\theta), shape (15 + 3 * m_k,)
    """
    legs = tuple(i for i in range(x.m) if stance[i])
    xs = State.from_bloesch(x, legs)
    m = len(legs)
    _, QL = transition_matrices(w - x.b_w, a - x.b_a, dt, imu, slip, m)
    draw = np.linalg.cholesky(QL) @ rng.normal(size=dim(m))
    pred = propagate(xs, a, w, dt)
    n = BASE + 3 * m
    R, T = sek3.compose(pred.R_WB, pred.T, *sek3.exp(draw[:n]))
    nxt = pred.with_group(R, T, pred.theta + draw[n:])
    feet = x.feet.copy()
    for j, leg in enumerate(legs):
        feet[leg] = nxt.feet[j]
    return Full(p=nxt.p, v=nxt.v, R_WB=nxt.R_WB, feet=feet, b_a=nxt.b_a, b_w=nxt.b_w), draw


def _swing(foot: np.ndarray, x: Full, i: int, n: int, true_C: np.ndarray, dt: float, phase: int,
           layout: Layout) -> np.ndarray:
    """
    Advances swing foot i toward its Raibert touchdown target with an 8 cm vertical clearance (no-op in true stance).
    Args:
        - foot: current world-frame contact position in m, shape (3,)
        - x: current full ground-truth state
        - i: contact index
        - n: interval index
        - true_C: ground-truth contact schedule, shape (K + 1, m)
        - dt: interval duration in s
        - phase: samples per gait phase
        - layout: contact layout
    Returns:
        - foot_next: updated world-frame contact position in m, shape (3,)
    """
    if true_C[n, i] and true_C[n + 1, i]:
        return foot
    after = np.flatnonzero(true_C[n + 1 :, i])
    before = np.flatnonzero(true_C[: n + 1, i])
    td = n + 1 + (after[0] if len(after) else len(true_C) - n - 1 + phase)
    lo = before[-1] if len(before) else n - phase
    target = x.p + x.R_WB @ layout.hips[i] + x.v * phase * dt / 2
    out = foot.copy()
    out[:2] += (target[:2] - foot[:2]) / max(td - n, 1)
    out[2] = 0.08 * np.sin(np.pi * min((n + 1 - lo) / max(td - lo, 1), 1.0))
    return out


def _measure(truth: list[Full], layout: Layout, sigma2_kin: np.ndarray, stale_rate: float,
             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Samples noisy body-frame contact measurements with rotated anisotropic covariances and optional stale repeats.
    Args:
        - truth: ground-truth state sequence of length K + 1
        - layout: contact layout with per-contact rotation axes
        - sigma2_kin: unrotated contact-0 diagonal kinematic variances in m^2, shape (3,)
        - stale_rate: probability of repeating the previous joint sample
        - rng: NumPy random generator
    Returns:
        - y: sampled body-frame contact positions in m, shape (K + 1, m, 3)
        - R_leg: per-contact kinematic covariance matrices in m^2, shape (m, 3, 3)
        - stale: repeated-sample boolean flags, shape (K + 1,)
    """
    m = layout.m
    rot = [so3.exp(layout.axes[i]) for i in range(m)]
    R_leg = np.array([rot[i] @ np.diag(sigma2_kin * (1.0 + 0.2 * i)) @ rot[i].T for i in range(m)])
    L = np.linalg.cholesky(R_leg)  # (m, 3, 3)
    y = np.stack([(s.feet - s.p) @ s.R_WB + np.einsum("ijk,ik->ij", L, rng.normal(size=(m, 3)))
                  for s in truth])  # (K + 1, m, 3)
    stale = np.zeros(len(truth), dtype=bool)
    if stale_rate > 0:
        stale[1:] = rng.uniform(size=len(truth) - 1) < stale_rate
        for k in np.flatnonzero(stale):
            y[k] = y[k - 1]
    return y, R_leg, stale


def _prior(x_true: Full, std: dict[str, float], rng: np.random.Generator) -> tuple[State, np.ndarray]:
    r"""
    Samples a contact-free initial estimate \hat x_0 so that x_{true} = \hat x_0 \boxplus \delta, \delta ~ N(0, P_0).
    Args:
        - x_true: initial full ground-truth state
        - std: per-block standard deviations for keys ("R", "v", "p", "b_w", "b_a")
        - rng: NumPy random generator
    Returns:
        - x0: sampled contact-free initial Hartley State
        - P0: diagonal left-increment prior covariance, shape (15, 15)
    """
    s = np.concatenate([np.full(3, std[k]) for k in ("R", "v", "p", "b_w", "b_a")])
    d = s * rng.normal(size=15)
    return boxplus(State.from_bloesch(x_true, ()), -d), np.diag(s**2)
