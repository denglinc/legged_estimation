r"""
Shared estimator inputs, continuous/discrete sensor noise parameters, kinematic measurement covariance, and contact
scheduling rules across the Bloesch and Hartley models.

Frames: W is the world frame (z up) and B is the IMU frame. Interval [t_k, t_{k+1}) holds one IMU reading:

    y_i = R_WB^\top (p_{c_i} - p) + n_{y_i}
    R_y = (\sigma_q^2 J) J^\top + blockdiag(\Sigma_{kin}, ..., \Sigma_{kin})      J = [J_i] stacked, (3 * k, n)

Contact rules on detected contacts C_k:

    stance_k = C_k \wedge C_{k+1}                                  Bloesch AND rule over an interval
    use_k = \neg(stale_k \wedge C_k)                               Bloesch stale-sample suppression in stance
    C'_k = C_k \wedge (C'_{k-1} \vee fresh_k)                      Hartley active contacts after step k
    correct_k = C'_{k-1} \wedge C_k \wedge fresh_k                 Hartley kinematic correction
    remove_k = C'_{k-1} \wedge \neg C_k                            Hartley liftoff marginalization
    add_k = \neg C'_{k-1} \wedge C_k \wedge fresh_k                Hartley touchdown augmentation
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRAVITY_NORM = 9.81
GRAVITY_W = np.array([0.0, 0.0, -GRAVITY_NORM])
GRAVITY_W.setflags(write=False)


def _positive3(name: str, a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.shape != (3,):
        raise ValueError(f"{name} must have three entries (a body-frame diagonal), got shape {a.shape}")
    if not np.all((a > 0.0) & np.isfinite(a)):
        raise ValueError(f"{name} must be positive and finite: a zero variance is a hard constraint, an infinite one "
                         f"no information, got {a}")
    a = a.copy()
    a.setflags(write=False)
    return a


def _positive(name: str, v: float) -> float:
    if not (np.isscalar(v) and 0.0 < float(v) < np.inf):
        raise ValueError(f"{name} must be a positive, finite number, got {v!r}")
    return float(v)


@dataclass(frozen=True)
class ImuNoise:
    """Continuous-time IMU noise power spectral densities."""

    sigma2_a: np.ndarray  # accelerometer density, body frame, diagonal, m^2/s^3, shape (3,)
    sigma2_w: float  # gyro density, isotropic, rad^2/s
    sigma2_ba: float  # accelerometer bias random walk, isotropic, m^2/s^5
    sigma2_bw: float  # gyro bias random walk, isotropic, rad^2/s^3

    def __post_init__(self) -> None:
        object.__setattr__(self, "sigma2_a", _positive3("sigma2_a", self.sigma2_a))
        for name in ("sigma2_w", "sigma2_ba", "sigma2_bw"):
            object.__setattr__(self, name, _positive(name, getattr(self, name)))


@dataclass(frozen=True)
class SlipNoise:
    """Continuous-time body-frame diagonal contact slip noise densities."""

    stance: np.ndarray  # m^2/s, shape (3,)
    swing: np.ndarray  # m^2/s, shape (3,); Bloesch model only

    def __post_init__(self) -> None:
        object.__setattr__(self, "stance", _positive3("slip stance", self.stance))
        object.__setattr__(self, "swing", _positive3("slip swing", self.swing))

    def isotropic_stance(self) -> float:
        """
        Extracts the isotropic scalar stance slip density required by Hartley's model.
        Returns:
            - sigma2_c: isotropic stance slip density in m^2/s
        Raises:
            - ValueError: if stance slip density is anisotropic across axes
        """
        if not np.all(self.stance == self.stance[0]):
            raise ValueError(f"Hartley's model needs an isotropic stance slip density, got {self.stance}")
        return float(self.stance[0])


@dataclass(frozen=True)
class KinematicNoise:
    """Per-sample joint encoder and body-frame kinematic model noise variances."""

    sigma2_q: float  # encoder noise per joint, rad^2
    sigma2_kin: np.ndarray  # kinematic-model noise, body frame, diagonal, m^2, shape (3,)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sigma2_q", _positive("sigma2_q", self.sigma2_q))
        object.__setattr__(self, "sigma2_kin", _positive3("sigma2_kin", self.sigma2_kin))


def kinematic_covariance(J: np.ndarray, noise: KinematicNoise) -> np.ndarray:
    r"""
    Evaluates the stacked kinematic measurement covariance R_y = (\sigma_q^2 J) J^\top + blockdiag(\Sigma_{kin}).
    Args:
        - J: contact joint Jacobians dy_i/dq in use order, in m/rad, shape (k, 3, n)
        - noise: per-sample kinematic noise variances
    Returns:
        - R_y: stacked kinematic covariance in m^2, shape (3 * k, 3 * k)
    """
    k = J.shape[0]
    stacked = J.reshape(3 * k, J.shape[2])  # (3 * k, n)
    return (noise.sigma2_q * stacked) @ stacked.T + np.kron(np.eye(k), np.diag(noise.sigma2_kin))


@dataclass(frozen=True)
class Interval:
    """IMU readings and stance flags held over one interval [t_k, t_{k+1})."""

    a: np.ndarray  # specific force held over the interval, B, m/s^2, shape (3,)
    w: np.ndarray  # angular rate held over the interval, B, rad/s, shape (3,)
    dt: float  # interval length, s
    stance: np.ndarray  # stance flags of the interval (AND rule), shape (m,)
    slip_scale: np.ndarray | None = None  # per-contact stance slip density multiplier, shape (m,), or None


@dataclass(frozen=True)
class Sample:
    """Kinematic measurements and contact flags at sample index k."""

    y: np.ndarray  # contact points in B, m, shape (m, 3)
    J: np.ndarray  # joint Jacobians in sensor order, m/rad, shape (m, 3, n)
    contact: np.ndarray  # detected contact flags C_k, shape (m,)
    fresh: bool  # whether the joint sample is not a repeat of the previous sample
    kin_use: np.ndarray  # Bloesch kinematic measurement mask, shape (m,)


@dataclass(frozen=True)
class StepInputs:
    """Single estimator step pairing the preceding IMU interval (None at start) with sample k."""

    k: int
    interval: Interval | None
    sample: Sample


@dataclass(frozen=True)
class Inputs:
    """Time-aligned estimator input sequence over T samples (interval k spans [t_k, t_{k+1}))."""

    dt: float  # nominal interval, s
    a: np.ndarray  # specific force held over each interval, B, m/s^2, shape (T-1, 3)
    w: np.ndarray  # angular rate held over each interval, B, rad/s, shape (T-1, 3)
    y: np.ndarray  # contact points in B, m, shape (T, m, 3)
    J: np.ndarray  # their joint Jacobians, sensor order, m/rad, shape (T, m, 3, n)
    contact: np.ndarray  # detected contact flags C_k, shape (T, m)
    stance: np.ndarray  # stance per interval (AND rule), shape (T-1, m)
    kin_use: np.ndarray  # Bloesch: kinematic measurements to use, shape (T, m)
    imu_stale: np.ndarray  # repeated IMU samples (held, as read), shape (T,)
    joint_stale: np.ndarray  # repeated joint samples (flagged), shape (T,)
    contacts: tuple[str, ...]  # contact names in leg order, length m
    kinds: tuple[str, ...]  # contact kinds, length m: "point", the only kind the measurement models hold
    # each interval's stance slip density per contact in units of the dataset's, shape (T-1, m), or None (Interval)
    slip_scale: np.ndarray | None = None

    def __post_init__(self) -> None:
        if len(self.kinds) != len(self.contacts):
            raise ValueError(f"{len(self.kinds)} contact kinds for the {len(self.contacts)} contacts {self.contacts}")
        others = [(name, kind) for name, kind in zip(self.contacts, self.kinds, strict=True) if kind != "point"]
        if others:
            raise ValueError(f"contacts {others} are not points: the measurement models hold point contacts only "
                             "(a flat foot's 6-D model is not implemented)")
        if self.slip_scale is not None:
            if np.shape(self.slip_scale) != (len(self.y) - 1, len(self.contacts)):
                raise ValueError(f"slip_scale has shape {np.shape(self.slip_scale)}, the log {len(self.y) - 1} "
                                 f"intervals of {len(self.contacts)} contacts")
            if not np.all((np.asarray(self.slip_scale) > 0.0) & np.isfinite(self.slip_scale)):
                raise ValueError("slip_scale must be positive and finite: a density scaled to zero is a hard "
                                 "constraint, to infinity no information")

    @property
    def steps(self) -> int:
        return len(self.y)

    def step(self, k: int, start: int) -> StepInputs:
        """
        Slices the interval and sample inputs for estimator step k.
        Args:
            - k: sample index in [start, T)
            - start: initial sample index of the run (has no preceding interval)
        Returns:
            - step_inputs: StepInputs pairing interval k - 1 (None when k == start) with sample k
        """
        if not start <= k < self.steps:
            raise ValueError(f"step {k} is outside [{start}, {self.steps})")
        interval = None
        if k > start:
            scale = None if self.slip_scale is None else self.slip_scale[k - 1]
            interval = Interval(a=self.a[k - 1], w=self.w[k - 1], dt=self.dt, stance=self.stance[k - 1],
                                slip_scale=scale)
        sample = Sample(y=self.y[k], J=self.J[k], contact=self.contact[k], fresh=not bool(self.joint_stale[k]),
                        kin_use=self.kin_use[k])
        return StepInputs(k=k, interval=interval, sample=sample)


def stance_on_intervals(contact: np.ndarray) -> np.ndarray:
    """
    Evaluates the interval AND rule stance_k = C_k and C_{k+1}.
    Args:
        - contact: detected contact flags C_k, shape (T, m)
    Returns:
        - stance: interval stance flags, shape (T - 1, m)
    """
    return contact[:-1] & contact[1:]


def kinematic_use(contact: np.ndarray, joint_stale: np.ndarray) -> np.ndarray:
    """
    Computes Bloesch's causal kinematic-measurement mask ~(stale_k and C_k), dropping stale samples in contact.
    Args:
        - contact: detected contact flags C_k, shape (T, m)
        - joint_stale: repeated joint-sample flags, shape (T,)
    Returns:
        - use: kinematic measurement mask per sample and contact, shape (T, m)
    """
    return ~(np.asarray(joint_stale, dtype=bool)[:, None] & np.asarray(contact, dtype=bool))  # (T, m)


@dataclass(frozen=True)
class ContactStep:
    """Per-contact Hartley state-management event masks at one sample."""

    correct: np.ndarray  # in state before and after with fresh sample, shape (m,)
    remove: np.ndarray  # in state before and liftoff at k, shape (m,)
    add: np.ndarray  # newly touched down with fresh sample, shape (m,)
    skipped: np.ndarray  # in state before and after with stale sample, shape (m,)
    deferred: np.ndarray  # newly in contact on stale sample (deferred until fresh), shape (m,)
    in_state: np.ndarray  # active contacts C'_k in state after step k, shape (m,)


def contact_step(in_state: np.ndarray, contact: np.ndarray, fresh: bool) -> ContactStep:
    """
    Applies Hartley's contact state-transition rule at a single sample.
    Args:
        - in_state: contacts C'_{k-1} in the state before the step, shape (m,)
        - contact: detected contact flags C_k, shape (m,)
        - fresh: whether the joint sample at k is fresh
    Returns:
        - events: ContactStep masks and updated active-contact mask C'_k
    """
    prev = np.asarray(in_state, dtype=bool)
    c = np.asarray(contact, dtype=bool)
    return ContactStep(
        correct=prev & c & fresh,
        remove=prev & ~c,
        add=~prev & c & fresh,
        skipped=prev & c & (not fresh),
        deferred=~prev & c & (not fresh),
        in_state=c & (prev | fresh),
    )


@dataclass(frozen=True)
class ContactEvents:
    """Hartley contact event masks over a log of T samples (False before start)."""

    in_state: np.ndarray  # shape (T, m)
    correct: np.ndarray  # shape (T, m)
    remove: np.ndarray  # shape (T, m)
    add: np.ndarray  # shape (T, m)
    skipped: np.ndarray  # shape (T, m)
    deferred: np.ndarray  # shape (T, m)


def contact_events(contact: np.ndarray, joint_stale: np.ndarray, start: int) -> ContactEvents:
    """
    Rolls out Hartley's contact rule from sample index start with an initially empty contact set.
    Args:
        - contact: detected contact flags C_k, shape (T, m)
        - joint_stale: repeated joint-sample flags, shape (T,)
        - start: initial sample index of the run
    Returns:
        - events: ContactEvents masks over steps 0..T-1
    """
    contact = np.asarray(contact, dtype=bool)
    steps, m = contact.shape
    out = {f: np.zeros((steps, m), dtype=bool) for f in ContactEvents.__dataclass_fields__}
    prev = np.zeros(m, dtype=bool)
    for k in range(start, steps):
        s = contact_step(prev, contact[k], not bool(joint_stale[k]))
        for f in out:
            out[f][k] = getattr(s, f)
        prev = s.in_state
    return ContactEvents(**out)
