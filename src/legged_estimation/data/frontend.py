r"""
The contact front end: each contact's normal force, flag and slip density at each sample from the joints and the IMU
alone, online and causal. The robot's own foot-force reading is not read; nothing of an estimate or of the truth enters,
so the flags and densities stay data.

    pi, b from robot/dynamics.py on the model with the armature         joint rows, the frame that moves with the base
    z_k = K pi_k + tau_k - b_k
    ybar_k = gamma_k ybar_j + (1 - gamma_k) z_k     gamma_k = 1 / (1 + K h_k), h_k = (k - j) dt, j the last fresh one
    tau_ext_k = K pi_k - ybar_k                     ybar_0 = z_0, so tau_ext_0 = b_0 - tau_0
    f_k = (J J^\top + lambda I)^{-1} J tau_ext_k    each contact's force on the robot, B; lambda 1e-8 of J J^\top's
                                                     largest diagonal entry
    n_{i,k} = f_{i,k} . u_k                          the normal force; u_k the specific force's direction, or that of
    u_k = s_k / |s_k|    s_k = gamma_k s_j + (1 - gamma_k) f_{s,k}    the specific force low-passed at K, or B's z
    C_{i,k}: stance once n >= F_enter for enter samples in a row, swing at the first n < F_leave
    p_{i,k} = 1 / (1 + exp(-(n_{i,k} - F_0) / s))  s_{i,k} = 1 / (min(p_{i,k}, p_{i,k+1}) + epsilon)
    (F_enter, F_leave, F_0, s) = shares L       L = the median over the still window of the contacts' mean n

The forces are in newtons, or (load_shares) shares of the load L each contact carries over the still window, which a
run measures at its start, before any flag is read: the thresholds follow the weight the robot stands with, as it is
estimated at the contact point, so a robot carrying more keeps its contacts, and so does a point whose force reads low
(a toe ahead of the sole's centre of pressure). Every robot here shares B1's: its 100 and 50 N, 150 and 15 N over its
own 167.9 N (robots/*/robot.yaml).

The observer is the backward Euler of the first-order low-pass of pi_dot + b - tau = J^\top f with gain K: y = K pi -
tau_ext obeys y_dot = K (z - y), and one step of length h gives the update above. A sample whose joint angles repeat
the previous ones exactly is a repeated packet (data/log.py stale_mask, the rule of the filters' fresh flag):
every output is held, the hysteresis does not count it, and the next fresh sample advances the observer, and the
specific force's low-pass, over the whole interval since the last one. The exit force lies below the entry force:
entering stance waits for enter samples, leaving it does not, as a foot kept in stance after it lifts pulls the base
along. The IMU is read as it arrives, the newest raw sample at t_k, never interpolated towards the next one; the
accelerometer's scale is the inputs' own, a constant from the still window at the start of a run, which only the
M_{., v} f_s term reads: from the window's end, where every run's first step is, no output reads a later sample. A run's
front end starts at the still window's start, in swing (data/preprocessing.py prepare_inputs). Where the specific force
vanishes the last normal direction is kept.

The slip density is the expected precision of a slip that is the stance density with probability p and the swing
density with 1 - p, for epsilon = stance / swing: p / sigma_st^2 + (1 - p) / sigma_sw^2 = (p + (1 - p) epsilon) /
sigma_st^2, which 1 / (p + epsilon) is to first order in epsilon.

The armature is fitted where the true contact force is zero, on the swing samples (fit_armature): one value per depth
along the contacts' chains (a quadruped's hip, thigh and calf; a humanoid leg's six), picked by the truth's labels in
evaluation or, with no motion capture, by the front end's own labels until they stop changing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from legged_estimation.data.dataset import FRONTEND_NORMALS, FrontendSpec, steps
from legged_estimation.data.log import SensorLog, stale_mask
from legged_estimation.robot.description import RobotDescription
from legged_estimation.robot.dynamics import BASE_DOF, Dynamics
from legged_estimation.robot.kinematics import Kinematics

MIN_SPECIFIC_FORCE = 1e-6  # m/s^2: below this the specific force has no direction and the last one is kept
DAMPING = 1e-8  # the damped normal equations of the contact forces, relative to the largest diagonal entry


def contact_forces(tau_ext: np.ndarray, J: np.ndarray) -> np.ndarray:
    r"""
    Solves J^\top f = tau_ext for contact forces by damped normal equations (J J^\top + lambda I) f = J tau_ext.
    Args:
        - tau_ext: external joint torques in sensor order, N m, shape (T, n_joints)
        - J: contact Jacobians dy_i/dq in B, m/rad, shape (T, m, 3, n_joints)
    Returns:
        - force: contact forces on the robot in B, N, shape (T, m, 3)
    """
    steps_, m, _, n = J.shape
    out = np.empty((steps_, m, 3))
    for k in range(steps_):
        A = J[k].reshape(3 * m, n)  # (3 * m, n_joints)
        G = A @ A.T  # (3 * m, 3 * m)
        out[k] = np.linalg.solve(G + DAMPING * np.max(np.diag(G)) * np.eye(3 * m), A @ tau_ext[k]).reshape(m, 3)
    return out


def still_load(normal_n: np.ndarray, still: slice) -> float:
    """
    Computes the median across still of the per-sample mean contact normal force.
    Args:
        - normal_n: contact normal forces, N, shape (T, m)
        - still: sample slice of the still window
    Returns:
        - load_n: median normal load per contact over still, N
    """
    return float(np.median(np.asarray(normal_n, dtype=float)[still].mean(axis=1)))


def at_load(frontend: FrontendSpec, load_n: float) -> FrontendSpec:
    """
    Resolves load_shares force thresholds into newtons by multiplying by load_n, or returns frontend unchanged.
    Args:
        - frontend: front-end specification
        - load_n: still-window normal load per contact, N
    Returns:
        - spec: FrontendSpec with force thresholds in newtons and load_shares=None
    """
    if frontend.load_shares is None:
        return frontend
    if not (np.isfinite(load_n) and load_n > 0.0):
        raise ValueError(f"the still window's load per contact must be positive, got {load_n} N")
    enter, leave, centre, scale = (float(share * load_n) for share in frontend.load_shares)
    return replace(frontend, enter_n=enter, leave_n=leave, probability_center_n=centre, probability_scale_n=scale,
                   load_shares=None)


def contact_probability(force_n: np.ndarray, frontend: FrontendSpec) -> np.ndarray:
    """
    Evaluates the logistic contact probability p = 1 / (1 + exp(-(force_n - F_0) / s)).
    Args:
        - force_n: contact normal forces, N, shape (T, m)
        - frontend: front-end specification with force thresholds in newtons
    Returns:
        - p: contact probabilities in (0, 1), shape (T, m)
    """
    if frontend.load_shares is not None:
        raise ValueError("the forces are shares of the still load: set them at the run's load first (at_load)")
    with np.errstate(over="ignore"):  # far below the centre exp overflows to inf, which is p = 0
        return 1.0 / (1.0 + np.exp(-(force_n - frontend.probability_center_n) / frontend.probability_scale_n))


def slip_scale(probability: np.ndarray, floor: float) -> np.ndarray:
    """
    Evaluates interval slip-variance multipliers s_{i,k} = 1 / (min(p_{i,k}, p_{i,k+1}) + floor).
    Args:
        - probability: contact probabilities p_{i,k}, shape (T, m)
        - floor: probability floor epsilon > 0
    Returns:
        - scale: interval slip-variance multipliers, shape (T - 1, m)
    """
    return 1.0 / (np.minimum(probability[:-1], probability[1:]) + floor)


@dataclass(frozen=True)
class FrontendStep:
    """
    What the front end gives at one sample.
    """

    tau_ext: np.ndarray  # the external joint torques, sensor order, N m, shape (n,)
    force: np.ndarray  # each contact's force on the robot, B, N, shape (m, 3)
    normal_n: np.ndarray  # each contact's normal force, N, shape (m,)
    contact: np.ndarray  # the flags, shape (m,)


@dataclass(frozen=True)
class FrontendTerms:
    """
    What the front end reads of a log, sample by sample: the joint rows of the momentum terms, the torques, the
    contacts' Jacobians, the specific force and which samples are fresh.
    """

    pi: np.ndarray  # the momentum's joint rows, sensor order, shape (T, n)
    b: np.ndarray  # the velocity-product and specific-force terms of those rows, shape (T, n)
    tau: np.ndarray  # the joint torques, N m, shape (T, n)
    J: np.ndarray  # the contacts' Jacobians, B, shape (T, m, 3, n)
    f_s: np.ndarray  # the specific force, scaled, B, m/s^2, shape (T, 3)
    qd: np.ndarray  # the joint velocities as read, rad/s, shape (T, n)
    fresh: np.ndarray  # whether each sample is a new packet, shape (T,)


@dataclass(frozen=True)
class FrontendTrace:
    """
    What the front end gives over a log.
    """

    tau_ext: np.ndarray  # shape (T, n)
    force: np.ndarray  # shape (T, m, 3)
    normal_n: np.ndarray  # shape (T, m)
    contact: np.ndarray  # C_k, shape (T, m)
    probability: np.ndarray  # p_{i,k}, shape (T, m)
    slip_scale: np.ndarray  # s_{i,k}, shape (T-1, m)
    still_load_n: float | None = None  # the still window's load per contact the forces were set at (load_shares)


def observer_update(ybar: np.ndarray, z: np.ndarray, h: float, gain: float) -> np.ndarray:
    """
    Advances the backward-Euler first-order low-pass y_dot = K (z - y) over step h.
    Args:
        - ybar: low-pass state at the last fresh sample, shape (...)
        - z: current input K * pi + tau - b, shape (...)
        - h: elapsed interval since the last fresh sample, s
        - gain: observer gain K, 1/s
    Returns:
        - ybar_next: updated low-pass state, shape (...)
    """
    gamma = 1.0 / (1.0 + gain * h)
    return gamma * ybar + (1.0 - gamma) * z


def hysteresis_step(state: np.ndarray, run: np.ndarray, normal_n: np.ndarray, enter_n: float, leave_n: float,
                    enter: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Advances per-contact stance hysteresis by one fresh sample.
    Args:
        - state: current stance flags, shape (m,)
        - run: consecutive swing samples at or above enter_n, shape (m,)
        - normal_n: current contact normal forces, N, shape (m,)
        - enter_n: stance entry threshold (>= leave_n), N
        - leave_n: stance exit threshold, N
        - enter: consecutive above-entry samples required to enter stance, >= 1
    Returns:
        - state_next: updated stance flags, shape (m,)
        - run_next: updated swing run counts, shape (m,)
    """
    run = np.where(~state & (normal_n >= enter_n), run + 1, 0)
    state = np.where(state, normal_n >= leave_n, run >= enter)
    return state, np.where(state, 0, run)


def hysteresis(normal_n: np.ndarray, enter_n: float, leave_n: float, enter: int,
               fresh: np.ndarray | None = None) -> np.ndarray:
    """
    Runs per-contact stance hysteresis across a log starting in swing, holding flags across stale packets.
    Args:
        - normal_n: contact normal forces, N, shape (T, m)
        - enter_n: stance entry threshold (>= leave_n), N
        - leave_n: stance exit threshold, N
        - enter: consecutive above-entry samples required to enter stance, >= 1
        - fresh: packet freshness mask (default: all True), shape (T,)
    Returns:
        - contact: stance flags over the log, shape (T, m)
    """
    _check_rule(enter_n, leave_n, enter)
    out = np.zeros(normal_n.shape, dtype=bool)
    state = np.zeros(normal_n.shape[1], dtype=bool)
    run = np.zeros(normal_n.shape[1], dtype=int)
    for k in range(len(normal_n)):
        if k == 0 or fresh is None or fresh[k]:
            state, run = hysteresis_step(state, run, normal_n[k], enter_n, leave_n, enter)
        out[k] = state
    return out


def _check_rule(enter_n: float, leave_n: float, enter: int) -> None:
    if not (np.isfinite(enter_n) and np.isfinite(leave_n) and enter_n >= leave_n):
        raise ValueError(f"the hysteresis needs finite forces with entry at or above exit, got {enter_n} N and "
                         f"{leave_n} N")
    if enter < 1:
        raise ValueError(f"stance must start after at least one sample at the entry force, got {enter}")


class FrontendCore:
    """
    Stateful per-sample momentum observer, damped contact-force solver, normal projection, and stance hysteresis.
    """

    def __init__(self, gain_per_s: float, enter_n: float, leave_n: float, enter: int, dt: float, m: int,
                 normal: str = "specific_force"):
        """
        Initializes observer, normal-direction filter, and hysteresis state for m contacts starting in swing.
        Args:
            - gain_per_s: momentum-observer gain K, 1/s
            - enter_n: stance entry threshold (>= leave_n), N
            - leave_n: stance exit threshold, N
            - enter: consecutive above-entry samples required to enter stance, >= 1
            - dt: nominal sample interval, s
            - m: number of contacts
            - normal: normal projection rule from FRONTEND_NORMALS
        """
        if not (np.isfinite(gain_per_s) and gain_per_s > 0.0 and dt > 0.0):
            raise ValueError(f"the observer needs a positive gain and interval, got {gain_per_s} 1/s and {dt} s")
        _check_rule(enter_n, leave_n, enter)
        if normal not in FRONTEND_NORMALS:
            raise ValueError(f"the normal must be one of {FRONTEND_NORMALS}, got {normal!r}")
        self.gain, self.enter_n, self.leave_n, self.enter, self.dt = gain_per_s, enter_n, leave_n, enter, dt
        self.normal = normal
        self.low_passed: np.ndarray | None = None  # the specific force low-passed at the observer's gain
        self.ybar: np.ndarray | None = None
        self.since = 0  # repeated samples since the last fresh one
        self.direction = np.array([0.0, 0.0, 1.0])
        self.state = np.zeros(m, dtype=bool)
        self.run = np.zeros(m, dtype=int)
        self.last: FrontendStep | None = None

    def step(self, pi: np.ndarray | None, b: np.ndarray | None, tau: np.ndarray | None, J: np.ndarray | None,
             f_s: np.ndarray | None, fresh: bool) -> FrontendStep:
        """
        Advances the observer and stance hysteresis by one sample, holding outputs on repeated packets.
        Args:
            - pi: joint rows of generalized momentum (None allowed on repeat), shape (n_joints,)
            - b: joint rows of velocity-product and specific-force term (None allowed on repeat), shape (n_joints,)
            - tau: joint torques in sensor order (None allowed on repeat), N m, shape (n_joints,)
            - J: contact Jacobians in B (None allowed on repeat), m/rad, shape (m, 3, n_joints)
            - f_s: scaled specific force in B (None allowed on repeat), m/s^2, shape (3,)
            - fresh: True if the sample is a new packet
        Returns:
            - out: front-end step outputs at this sample
        """
        if self.last is not None and not fresh:
            self.since += 1
            return self.last
        z = self.gain * np.asarray(pi) + np.asarray(tau) - np.asarray(b)
        h = (self.since + 1) * self.dt
        self.ybar = z if self.ybar is None else observer_update(self.ybar, z, h, self.gain)
        self.since = 0
        tau_ext = self.gain * np.asarray(pi) - self.ybar  # (n_joints,)
        force = contact_forces(tau_ext[None], np.asarray(J)[None])[0]  # (m, 3)
        if self.normal == "body_z":
            normal_n = force[:, 2].copy()
        else:
            up = np.asarray(f_s, dtype=float)
            if self.normal == "specific_force_low_passed":
                self.low_passed = up.copy() if self.low_passed is None else \
                    observer_update(self.low_passed, up, h, self.gain)
                up = self.low_passed
            norm = float(np.linalg.norm(up))
            if norm > MIN_SPECIFIC_FORCE:
                self.direction = up / norm
            normal_n = force @ self.direction  # (m,)
        self.state, self.run = hysteresis_step(self.state, self.run, normal_n, self.enter_n, self.leave_n,
                                               self.enter)
        self.last = FrontendStep(tau_ext=tau_ext, force=force, normal_n=normal_n, contact=self.state.copy())
        return self.last


def enter_samples(frontend: FrontendSpec, dt: float, where: str) -> int:
    """
    Converts frontend.enter_after_s to required consecutive above-entry sample count steps(enter_after_s, dt) + 1.
    Args:
        - frontend: front-end specification
        - dt: sample interval, s
        - where: configuration label for error reporting
    Returns:
        - enter: consecutive samples >= 1 required to enter stance
    """
    return steps(frontend.enter_after_s, dt, f"{where} frontend.enter_after_s") + 1


class ContactFrontend:
    """
    Causal online contact front end evaluating dynamics, kinematics, observer, and hysteresis per sensor packet.
    """

    def __init__(self, dynamics: Dynamics, kinematics: Kinematics, frontend: FrontendSpec, dt: float,
                 accel_scale: float, where: str = "frontend"):
        """
        Pairs robot dynamics and kinematics with a FrontendCore configured in newtons.
        Args:
            - dynamics: free-flyer dynamics built with frontend.armature_kgm2
            - kinematics: contact kinematics built from the same robot description
            - frontend: front-end specification with force thresholds in newtons
            - dt: nominal sample interval, s
            - accel_scale: accelerometer scale factor from the still window
            - where: configuration label for error reporting
        """
        if dynamics.robot is not kinematics.robot:
            diff = dynamics.robot.difference(kinematics.robot)
            if diff is not None:
                raise ValueError(f"the dynamics and the kinematics do not pair ({diff}); build both from one "
                                 "description")
        self.dynamics, self.kinematics, self.accel_scale = dynamics, kinematics, accel_scale
        self.core = FrontendCore(frontend.gain_per_s, frontend.enter_n, frontend.leave_n,
                                 enter_samples(frontend, dt, where), dt, kinematics.robot.m, frontend.normal)
        self.last_q: np.ndarray | None = None

    def step(self, q: np.ndarray, qd: np.ndarray, tau: np.ndarray, acc: np.ndarray, gyro: np.ndarray) -> FrontendStep:
        """
        Processes one raw joint and IMU sample causally without look-ahead.
        Args:
            - q: joint angles in sensor order, rad, shape (n_joints,)
            - qd: joint velocities in sensor order, rad/s, shape (n_joints,)
            - tau: joint torques in sensor order, N m, shape (n_joints,)
            - acc: raw specific force in B, m/s^2, shape (3,)
            - gyro: raw angular rate in B, rad/s, shape (3,)
        Returns:
            - out: front-end outputs at this sample
        """
        fresh = self.last_q is None or not np.array_equal(q, self.last_q)
        self.last_q = np.array(q, dtype=float)
        if not fresh:
            return self.core.step(None, None, None, None, None, False)
        f_s = np.asarray(acc, dtype=float) * self.accel_scale
        pi, b = self.dynamics.momentum_terms(q, gyro, qd, f_s)
        _, J = self.kinematics.contacts(q)
        return self.core.step(pi[BASE_DOF:], b[BASE_DOF:], tau, J, f_s, True)


def frontend_terms(log: SensorLog, dynamics: Dynamics, kinematics: Kinematics, accel_scale: float,
                   where: str = "frontend") -> FrontendTerms:
    """
    Precomputes joint-row momentum terms, contact Jacobians, scaled specific force, and freshness across log.
    Args:
        - log: sensor log containing joint velocities and torques
        - dynamics: robot dynamics model
        - kinematics: robot kinematics model
        - accel_scale: accelerometer scale factor
        - where: log label for error reporting
    Returns:
        - terms: precomputed per-sample front-end inputs
    """
    if log.qd_joint is None or log.tau_joint is None:
        raise ValueError(f"{where}: the contact front end needs the joints' velocities and torques; the log has none")
    for model in (dynamics, kinematics):
        if model.robot is not log.robot:
            diff = model.robot.difference(log.robot)
            if diff is not None:
                raise ValueError(f"the front end's models and the log do not pair ({diff}); build them from one "
                                 "description")
    f_s, w = log.acc * accel_scale, log.gyro
    q, qd, tau = log.q_joint, log.qd_joint, log.tau_joint
    fresh = ~stale_mask(log.q_joint)
    pi, b = dynamics.momentum_log(q, w, qd, f_s)
    _, J = kinematics.contacts_log(q)
    return FrontendTerms(pi=pi[:, BASE_DOF:], b=b[:, BASE_DOF:], tau=np.asarray(tau, dtype=float), J=J,
                         f_s=np.asarray(f_s, dtype=float), qd=np.asarray(qd, dtype=float), fresh=fresh)


def run_core(terms: FrontendTerms, frontend: FrontendSpec, dt: float, where: str = "frontend",
             start: int = 0) -> FrontendTrace:
    """
    Steps FrontendCore across terms from sample start onward (initialized in swing, NaN/swing before start).
    Args:
        - terms: precomputed front-end terms over T samples
        - frontend: front-end specification with force thresholds in newtons
        - dt: sample interval, s
        - where: configuration label for error reporting
        - start: first sample processed by the front end
    Returns:
        - trace: forces, contact flags, probabilities, and slip scales over the log
    """
    steps_, m = terms.J.shape[0], terms.J.shape[1]
    if not 0 <= start < steps_:
        raise ValueError(f"{where}: the front end starts at sample {start}, outside the log's {steps_}")
    core = FrontendCore(frontend.gain_per_s, frontend.enter_n, frontend.leave_n, enter_samples(frontend, dt, where),
                        dt, m, frontend.normal)
    tau_ext = np.full(terms.tau.shape, np.nan)
    force = np.full((steps_, m, 3), np.nan)
    normal_n = np.full((steps_, m), np.nan)
    contact = np.zeros((steps_, m), dtype=bool)
    for k in range(start, steps_):
        out = core.step(terms.pi[k], terms.b[k], terms.tau[k], terms.J[k], terms.f_s[k], bool(terms.fresh[k]))
        tau_ext[k], force[k], normal_n[k], contact[k] = out.tau_ext, out.force, out.normal_n, out.contact
    probability = contact_probability(normal_n, frontend)
    scale = np.ones((steps_ - 1, m))
    scale[start:] = slip_scale(probability[start:], frontend.probability_floor)
    return FrontendTrace(tau_ext=tau_ext, force=force, normal_n=normal_n, contact=contact, probability=probability,
                         slip_scale=scale)


def causal_observer(pi: np.ndarray, b: np.ndarray, tau: np.ndarray, fresh: np.ndarray, dt: float,
                    gain: float) -> np.ndarray:
    """
    Runs the backward-Euler momentum observer over arbitrary rows, holding outputs across repeated packets.
    Args:
        - pi: momentum rows, shape (T, r)
        - b: velocity-product and specific-force rows, shape (T, r)
        - tau: torque rows, shape (T, r)
        - fresh: packet freshness mask, shape (T,)
        - dt: nominal sample interval, s
        - gain: observer gain K, 1/s
    Returns:
        - tau_ext: observer output K * pi - ybar, shape (T, r)
    """
    out = np.empty(np.shape(pi))
    ybar = None
    since = 0
    for k in range(len(pi)):
        if ybar is not None and not fresh[k]:
            since += 1
            out[k] = out[k - 1]
            continue
        z = gain * pi[k] + tau[k] - b[k]
        ybar = z if ybar is None else observer_update(ybar, z, (since + 1) * dt, gain)
        since = 0
        out[k] = gain * pi[k] - ybar
    return out


def frontend_models(robot: RobotDescription, frontend: FrontendSpec) -> tuple[Dynamics, Kinematics]:
    return Dynamics(robot, armature_kgm2=frontend.armature_kgm2), Kinematics(robot)


def run_core_at(terms: FrontendTerms, frontend: FrontendSpec, dt: float, where: str = "frontend", start: int = 0,
                still: slice | None = None) -> FrontendTrace:
    """
    Runs run_core with thresholds in newtons or resolved from load_shares times the still-window normal load.
    Args:
        - terms: precomputed front-end terms over T samples
        - frontend: front-end specification (newtons or load_shares)
        - dt: sample interval, s
        - where: configuration label for error reporting
        - start: first sample processed by the front end
        - still: still-window slice used to measure load per contact when frontend.load_shares is set
    Returns:
        - trace: front-end trace with still_load_n populated when load_shares is used
    """
    if frontend.load_shares is None:
        return run_core(terms, frontend, dt, where, start)
    if still is None:
        raise ValueError(f"{where}: the front end's forces are shares of the still load: give the still window")
    load = still_load(run_core(terms, at_load(frontend, 1.0), dt, where, start).normal_n, still)
    return replace(run_core(terms, at_load(frontend, load), dt, where, start), still_load_n=load)


def run_frontend(log: SensorLog, frontend: FrontendSpec, accel_scale: float, start: int = 0,
                 where: str = "frontend", still: slice | None = None) -> FrontendTrace:
    """
    Builds robot dynamics and kinematics and runs the contact front end over log from sample start onward.
    Args:
        - log: sensor log containing joint velocities and torques
        - frontend: front-end specification
        - accel_scale: accelerometer scale factor
        - start: first sample processed by the front end
        - where: log label for error reporting
        - still: still-window slice required when frontend.load_shares is set
    Returns:
        - trace: front-end forces, contact flags, probabilities, and slip scales
    """
    dynamics, kinematics = frontend_models(log.robot, frontend)
    return run_core_at(frontend_terms(log, dynamics, kinematics, accel_scale, where), frontend, log.dt, where, start,
                       still)


def interior(flags: np.ndarray, margin: int) -> np.ndarray:
    """
    Erodes boolean phase runs by margin samples on both sides of every transition and log boundary.
    Args:
        - flags: boolean phase mask, shape (T, m)
        - margin: samples excluded from each edge, >= 0
    Returns:
        - mask: interior boolean mask, shape (T, m)
    """
    flags = np.asarray(flags, dtype=bool)
    out = flags.copy()
    for shift in range(1, margin + 1):
        out[shift:] &= flags[:-shift]
        out[:-shift] &= flags[shift:]
        out[:shift] = False
        out[-shift:] = False
    return out


def swing_fit(r0: np.ndarray, u: np.ndarray, swing: np.ndarray, groups: dict) -> dict:
    """
    Fits one armature a_g = -sum(r0 * u) / sum(u * u) per joint group over swing samples.
    Args:
        - r0: zero-armature observer torque residual, N m, shape (T, n_joints)
        - u: observer response to joint velocities, rad/s^2, shape (T, n_joints)
        - swing: swing-phase mask per joint, shape (T, n_joints)
        - groups: mapping from group key to sensor joint indices
    Returns:
        - fit: mapping from group key to least-squares armature, kg m^2
    """
    out = {}
    for name, joints in groups.items():
        mask = np.asarray(swing)[:, joints]
        r, x = np.asarray(r0)[:, joints][mask], np.asarray(u)[:, joints][mask]
        if not len(x) or not np.any(x):
            raise ValueError(f"group {name!r} has no swing sample with motion to fit")
        out[name] = float(-np.sum(r * x) / np.sum(x * x))
    return out


def contact_chains(kinematics: Kinematics) -> list[list[int]]:
    """
    Lists sensor joint indices along each kinematic chain from the root body to its contact frame.
    Args:
        - kinematics: robot contact kinematics
    Returns:
        - chains: per-contact ordered list of sensor joint indices
    """
    model = kinematics.model
    imu = set(model.supports[model.frames[kinematics.imu_id].parentJoint])
    return [[int(kinematics.sensor_column[model.joints[j].idx_v]) for j in model.supports[model.frames[f].parentJoint]
             if j not in imu] for f in kinematics.contact_ids]


def joint_depths(kinematics: Kinematics) -> dict[int, list[int]]:
    """
    Groups contact-chain joints by 1-based kinematic depth from the root body.
    Args:
        - kinematics: robot contact kinematics
    Returns:
        - depths: mapping from 1-based chain depth to sorted sensor joint indices
    """
    groups: dict[int, set[int]] = {}
    for chain in contact_chains(kinematics):
        for depth, joint in enumerate(chain, 1):
            groups.setdefault(depth, set()).add(joint)
    return {depth: sorted(joints) for depth, joints in sorted(groups.items())}


@dataclass(frozen=True)
class ArmatureFit:
    """
    Swing-phase least-squares joint-armature fit by kinematic chain depth and joint name.
    """

    by_depth: dict[int, float]  # the least-squares fit per depth along the chains, kg m^2, a negative one kept
    armature_kgm2: dict[str, float]  # per joint by name, a negative fit as 0, a joint on no chain 0
    iterations: int  # the fits made
    converged: bool  # the last two fits picked the same swing samples (always, with labels given)
    history: list[dict[int, float]]  # by_depth after each fit


def fit_margin(gain_per_s: float, dt: float) -> int:
    """
    Computes transition exclusion margin ceil(4 / (gain_per_s * dt)) equal to four observer time constants.
    Args:
        - gain_per_s: momentum-observer gain K, 1/s
        - dt: sample interval, s
    Returns:
        - margin: samples excluded on each side of a contact transition
    """
    return int(np.ceil(4.0 / (gain_per_s * dt)))


def fit_armature(log: SensorLog, frontend: FrontendSpec, accel_scale: float, labels: np.ndarray | None = None,
                 margin: int | None = None, window: slice | None = None, initial: dict[str, float] | None = None,
                 max_iterations: int = 20, still: slice | None = None) -> ArmatureFit:
    """
    Fits per-depth joint armatures by least squares on interior swing samples, iterating self-labels if labels is None.
    Note: Negative depth estimates are clamped to 0 in armature_kgm2 while preserved in by_depth.
    Args:
        - log: sensor log containing joint velocities and torques
        - frontend: front-end specification (all fields except armature_kgm2 used)
        - accel_scale: accelerometer scale factor
        - labels: optional external contact flags, shape (T, m), or None for fixed-point self-labeling
        - margin: transition exclusion margin in samples (default: fit_margin(gain_per_s, dt))
        - window: sample slice used for fitting (default: full log)
        - initial: initial armature mapping by joint name for self-labeling (default: zeros)
        - max_iterations: maximum self-labeling iterations when labels is None
        - still: still-window slice required when frontend.load_shares is set
    Returns:
        - fit: fitted per-depth and per-joint armatures with convergence status and history
    """
    names = log.robot.joint_names
    zero = replace(frontend, armature_kgm2=dict.fromkeys(names, 0.0))
    dynamics, kinematics = frontend_models(log.robot, zero)
    terms = frontend_terms(log, dynamics, kinematics, accel_scale)
    gain = frontend.gain_per_s
    margin = fit_margin(gain, log.dt) if margin is None else margin
    r0 = causal_observer(terms.pi, terms.b, terms.tau, terms.fresh, log.dt, gain)
    zeros = np.zeros_like(terms.qd)
    u = causal_observer(terms.qd, zeros, zeros, terms.fresh, log.dt, gain)
    contact_of = np.full(len(names), -1)
    for i, chain in enumerate(contact_chains(kinematics)):
        contact_of[chain] = i
    depths = joint_depths(kinematics)
    window = slice(0, log.steps) if window is None else window
    inside = np.zeros(log.steps, dtype=bool)
    inside[window] = True
    a = np.array([float((initial or {}).get(n, 0.0)) for n in names])
    history: list[dict[int, float]] = []
    masks: list[np.ndarray] = []
    converged = False
    for _ in range(1 if labels is not None else max_iterations):
        if labels is None:
            flags = run_core_at(replace(terms, pi=terms.pi + a * terms.qd), frontend, log.dt, still=still).contact
        else:
            flags = np.asarray(labels, dtype=bool)
        swing = interior(~flags, margin)[:, np.maximum(contact_of, 0)] & (contact_of >= 0) & inside[:, None]
        fit = swing_fit(r0, u, swing, depths)
        history.append(fit)
        a = np.zeros(len(names))
        for depth, joints in depths.items():
            a[joints] = max(fit[depth], 0.0)
        masks.append(swing)
        if labels is not None or (len(masks) > 1 and np.array_equal(masks[-1], masks[-2])):
            converged = True
            break
        if len(masks) > 2 and np.array_equal(masks[-1], masks[-3]):  # a two-cycle: no fixed point
            break
    return ArmatureFit(by_depth=history[-1], armature_kgm2={n: float(v) for n, v in zip(names, a, strict=True)},
                       iterations=len(history), converged=converged, history=history)
