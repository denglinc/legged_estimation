r"""
From a sensor log to estimator inputs, causally: the inputs of sample k read sample k and those before it, never a later
one, so that a run on a stored log and an online one (online.py) step through the same inputs. Only sensors enter; the
truth is not an argument.

    stale_k = (x_k == x_{k-1}) in every column           a repeat of the previous onboard packet
    s_a = g / |mean of a over the still window|          the accelerometer's scale
    interval k holds raw sample k + j                    the sample nearest its middle once the lag is removed
    j = round(lag/dt + 1/2)                              B1: j = 1; j = 0 for an IMU read with the joints
    C_k, s_{i,k}                                         the contact front end's flags and slip density
    use_k = \neg(stale_k \wedge C_k)                     Bloesch: models/sensors.py kinematic_use

A run starts with the robot standing still: its still window is the first startup_still_s of the log's own, [s_0,
min(s_1, s_0 + startup_still_s)), the accelerometer's scale, the tilt and the gyro's bias come from it, and the first
step is at its end. The front end starts at s_0, in swing, as online at the robot's start; before s_0 a log's samples
are not the run's: no contact, no repeat, and a slip density of the dataset's. A repeated IMU sample is held as read,
the previous one, never interpolated towards the next; a repeated joint sample is flagged, never filled: what a repeat
means for an update is each model's rule (models/sensors.py). dt is the dataset's nominal interval; the timestamps are
checked against it and never differenced.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from legged_estimation.data.dataset import DatasetSpec, steps
from legged_estimation.data.frontend import run_frontend
from legged_estimation.data.log import SensorLog, stale_mask
from legged_estimation.models.sensors import GRAVITY_NORM, Inputs, kinematic_use, stance_on_intervals
from legged_estimation.robot.kinematics import Kinematics

HOLD_AMBIGUITY = 0.05  # samples: a lag this close to a whole number of samples leaves no sample nearest the middle
# A start is refused above these (startup_refusal): the rms about its mean over the still window of the rate and of the
# specific force. Standing, every log here reads 0.007 to 0.019 rad/s and 0.07 to 0.14 m/s^2 (the IMU's noise and the
# controller's sway), so the bounds stand 2.6 and 3.7 times above them.
STILL_GYRO_RADPS = 0.05
STILL_ACC_MPS2 = 0.5


def accelerometer_scale(acc: np.ndarray, window: slice) -> float:
    """
    Computes the gravity scale factor g / |mean(acc[window])| over a still window.
    Args:
        - acc: specific force in B, m/s^2, shape (T, 3)
        - window: sample slice of the still window
    Returns:
        - scale: accelerometer scale factor
    """
    return GRAVITY_NORM / float(np.linalg.norm(acc[window].mean(axis=0)))


def hold_offset(lag_s: float, dt: float, hold: str = "nearest_to_midpoint") -> int:
    """
    Selects the raw IMU sample offset in {0, 1} held over interval [t_k, t_{k+1}]: sample k + offset.
    Note: nearest_to_midpoint refuses lags within HOLD_AMBIGUITY samples of an integer; interval_start requires lag_s=0.
    Args:
        - lag_s: IMU lag behind the joint clock, s
        - dt: nominal sample interval, s
        - hold: hold rule, nearest_to_midpoint or interval_start
    Returns:
        - offset: raw sample index offset, 0 or 1
    """
    if hold == "interval_start":
        if lag_s != 0.0:
            raise ValueError(f"the hold interval_start takes an IMU read with the joints; an IMU lag of {lag_s} s "
                             f"takes nearest_to_midpoint")
        return 0
    if hold != "nearest_to_midpoint":
        raise ValueError(f"unknown IMU hold rule {hold!r}")
    x = lag_s / dt + 0.5
    if abs((x - np.floor(x)) - 0.5) < HOLD_AMBIGUITY:
        raise ValueError(f"an IMU lag of {lag_s} s is within {HOLD_AMBIGUITY} samples of a whole number of {dt} s "
                         f"samples, so no sample is nearest the middle; a synchronized IMU holds the reading of t_k, "
                         f"the hold interval_start")
    offset = int(round(x))
    if offset not in (0, 1):
        raise ValueError(f"an IMU lag of {lag_s} s holds sample k + {offset}; only 0 or 1 keep every interval covered")
    return offset


@dataclass(frozen=True)
class StillWindow:
    """
    The statistics of the still window that initialization uses; the run starts at its end.
    """

    start: int  # first sample
    end: int  # one past the last sample, = the run's first step k0
    accel_scale: float  # g / |mean specific force|
    up_b: np.ndarray  # mean scaled specific force over the window, B, m/s^2, shape (3,)
    gyro_mean: np.ndarray  # mean angular rate over the window, B, rad/s, shape (3,)


def still_slice(log: SensorLog, spec: DatasetSpec) -> slice:
    """
    Returns the startup still-window sample slice [s_0, min(s_1, s_0 + startup_still_s)).
    Args:
        - log: sensor log
        - spec: dataset specification
    Returns:
        - window: startup still-window slice
    """
    start = steps(spec.still_window_s[0], log.dt, f"{spec.name} still_window_s start")
    end = steps(spec.still_window_s[1], log.dt, f"{spec.name} still_window_s end")
    end = min(end, start + steps(spec.startup_still_s, log.dt, f"{spec.name} startup still_s"))
    if end >= log.steps:
        raise ValueError(f"{spec.name}: the still window ends at sample {end}; the log has {log.steps}")
    return slice(start, end)


def still_window(log: SensorLog, spec: DatasetSpec) -> StillWindow:
    """
    Computes startup still-window sample bounds, accelerometer scale, and mean IMU vectors.
    Args:
        - log: sensor log
        - spec: dataset specification
    Returns:
        - stats: still-window bounds and IMU summary statistics
    """
    window = still_slice(log, spec)
    scale = accelerometer_scale(log.acc, window) if spec.imu.accel_scale == "still_window" else 1.0
    return StillWindow(start=window.start, end=window.stop, accel_scale=scale,
                       up_b=(log.acc[window] * scale).mean(axis=0), gyro_mean=log.gyro[window].mean(axis=0))


def still_refusal(acc: np.ndarray, gyro: np.ndarray) -> str | None:
    """
    Checks that still-window IMU scatter stays within STILL_GYRO_RADPS and STILL_ACC_MPS2 and mean |acc| >= 0.5 * g.
    Args:
        - acc: raw specific force over the still window, m/s^2, shape (T_still, 3)
        - gyro: raw angular rate over the still window, rad/s, shape (T_still, 3)
    Returns:
        - reason: refusal message if stillness or gravity norm fails, else None
    """
    acc, gyro = np.asarray(acc, dtype=float), np.asarray(gyro, dtype=float)
    spread_w = float(np.sqrt(np.mean(np.sum((gyro - gyro.mean(axis=0)) ** 2, axis=1))))
    spread_a = float(np.sqrt(np.mean(np.sum((acc - acc.mean(axis=0)) ** 2, axis=1))))
    if not (spread_w <= STILL_GYRO_RADPS and spread_a <= STILL_ACC_MPS2):
        return (f"the IMU moves over the still window: rate rms {spread_w:.3f} rad/s (at most {STILL_GYRO_RADPS}), "
                f"specific force rms {spread_a:.3f} m/s^2 (at most {STILL_ACC_MPS2})")
    norm = float(np.linalg.norm(acc.mean(axis=0)))
    if not norm >= 0.5 * GRAVITY_NORM:
        return f"the specific force over the still window is {norm:.3f} m/s^2, not gravity's"
    return None


def stance_refusal(contact_end: np.ndarray, contacts: tuple[str, ...]) -> str | None:
    """
    Checks that all contacts are in stance at the end of the still window.
    Args:
        - contact_end: front-end stance flags at the last still-window sample, shape (m,)
        - contacts: contact names in leg order
    Returns:
        - reason: refusal message naming out-of-stance contacts, or None
    """
    out = [name for name, on in zip(contacts, np.asarray(contact_end, dtype=bool), strict=True) if not on]
    return f"contacts {out} are not in stance at the still window's end" if out else None


def startup_refusal(acc: np.ndarray, gyro: np.ndarray, contact_end: np.ndarray,
                    contacts: tuple[str, ...]) -> str | None:
    """
    Checks both IMU stillness over the still window and full-stance contact at its end.
    Args:
        - acc: raw specific force over the still window, m/s^2, shape (T_still, 3)
        - gyro: raw angular rate over the still window, rad/s, shape (T_still, 3)
        - contact_end: front-end stance flags at the last still-window sample, shape (m,)
        - contacts: contact names in leg order
    Returns:
        - reason: refusal message if startup checks fail, or None
    """
    return still_refusal(acc, gyro) or stance_refusal(contact_end, contacts)


def check_times(log: SensorLog) -> None:
    """
    Verifies that all timestamps log.t lie within 1e-9 s of the nominal grid k * log.dt.
    Args:
        - log: sensor log to validate
    """
    k = np.arange(log.steps)
    err = np.abs(log.t - k * log.dt).max()
    if err > 1e-9:
        raise ValueError(f"timestamps depart from k dt by up to {err} s; the estimators assume the nominal dt")


def run_stale(x: np.ndarray, start: int) -> np.ndarray:
    """
    Computes the repeat-packet mask for a run starting at sample start (False through sample start).
    Args:
        - x: sampled signal, shape (T, d)
        - start: first sample index of the run
    Returns:
        - stale: repeat-packet mask, shape (T,)
    """
    stale = stale_mask(x)
    stale[: start + 1] = False
    return stale


def prepare_inputs(log: SensorLog, spec: DatasetSpec, kinematics: Kinematics | None = None) -> Inputs:
    """
    Builds causal estimator inputs from log: held IMU samples, forward kinematics, front-end contacts, and slip scales.
    Args:
        - log: sensor log containing joint velocities and torques
        - spec: dataset specification
        - kinematics: optional contact kinematics model (default: built from log.robot)
    Returns:
        - inputs: causal estimator inputs over all log intervals
    """
    kinematics = Kinematics(log.robot) if kinematics is None else kinematics
    if kinematics.robot is not log.robot:
        diff = kinematics.robot.difference(log.robot)
        if diff is not None:
            raise ValueError(f"the kinematics and the log do not pair ({diff}); build both from one description")
    if tuple(log.robot.imu_rpy_rad) != tuple(spec.imu.mounting_rpy_rad):
        raise ValueError(f"{spec.name}: the IMU is mounted at {spec.imu.mounting_rpy_rad} rad, the log's description "
                         f"at {log.robot.imu_rpy_rad}; read the log through the dataset's mounting "
                         "(pipeline.load_recording)")
    if abs(log.dt - spec.dt_s) > 1e-12 * spec.dt_s:
        raise ValueError(f"{spec.name}: the log's dt is {log.dt} s, the robot's cycle {spec.dt_s} s (robot.yaml clock)")
    check_times(log)
    sw = still_window(log, spec)
    raw = np.concatenate([log.acc * sw.accel_scale, log.gyro], axis=1)  # (T, 6)
    offset = hold_offset(spec.imu.lag_s, log.dt, spec.imu.hold)
    held = raw[offset : log.steps - 1 + offset]  # (T - 1, 6)
    y, J = kinematics.contacts_log(log.q_joint)
    trace = run_frontend(log, spec.frontend, sw.accel_scale, start=sw.start, where=spec.name,
                         still=still_slice(log, spec))
    joint_stale = run_stale(log.q_joint, sw.start)
    return Inputs(
        dt=log.dt,
        a=held[:, :3],
        w=held[:, 3:],
        y=y,
        J=J,
        contact=trace.contact,
        stance=stance_on_intervals(trace.contact),
        kin_use=kinematic_use(trace.contact, joint_stale),
        imu_stale=run_stale(np.concatenate([log.acc, log.gyro], axis=1), sw.start),
        joint_stale=joint_stale,
        contacts=log.robot.contact_names,
        kinds=tuple(c.kind for c in log.robot.contacts),
        slip_scale=trace.slip_scale,
    )
