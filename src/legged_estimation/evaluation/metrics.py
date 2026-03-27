r"""
The evaluation of an estimated trajectory against a dataset's ground truth, per timeline segment, and the consistency
of its covariance:

    \hat v^{band} = \kappa \star \int \hat v dt
        the truth's derivative kernel on the integral: \hat v low-passed as the truth
    {}^B\hat v^{band} = \hat R^\top \hat v^{band}
        body frame with the estimate's own attitude: free of the yaw
    \phi_W = \hat R Log(\hat R^\top R)
        attitude error in W: (\phi_x, \phi_y) tilt, \phi_z yaw
    NEES = e^\top (J P J^\top + \Sigma_{truth})^{-1} e                    tilt (2) and body velocity (3) only
    NIS_i = \nu_i^\top S_{ii}^{-1} \nu_i
        \chi^2_3 for a contact in stance on the preceding interval

The body-velocity covariance uses J = [\hat R^\top, [\hat R^\top \hat v]_\times] on (\delta v, \delta\theta), the
first-order map of \hat R^\top \hat v in Bloesch's error, with the raw \hat v: the band limit applies only to the error
e. The tilt covariance is the horizontal block of \hat R P_{\theta\theta} \hat R^\top. The truth's own noise is added to
the covariance. A constant world-frame tilt offset, fitted over the first tilt_offset_s of the run, is removed before
the tilt error is scored; the fit of two offsets (world and body) is a diagnostic.

Every time constant and the segment of the headline numbers are the dataset's (dataset.yaml evaluation, in seconds).
Drift reports both median and 90th-percentile windowed horizontal error, and a segment is scored only if it is longer
than two kernel lengths. The convolution is a correlation (np.convolve would flip the derivative's sign); the integral
is the trapezoid rule.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from legged_estimation.data.dataset import EvaluationSpec, steps
from legged_estimation.data.log import Truth
from legged_estimation.lie import so3


@dataclass(frozen=True)
class Trajectory:
    """
    An estimated trajectory from sample k0, one row per sample: the fields every estimator logs.
    """

    k0: int
    p: np.ndarray  # position, W, m, shape (n, 3)
    v: np.ndarray  # velocity, W, m/s, shape (n, 3)
    R: np.ndarray  # attitude R_WB, B to W, shape (n, 3, 3)
    P_vth: np.ndarray | None = None  # covariance of (v, theta), Bloesch's error, shape (n, 6, 6)
    nu: np.ndarray | None = None  # innovations, B, shape (n, M, 3)
    S: np.ndarray | None = None  # their covariance blocks, shape (n, M, 3, 3)
    P_diag: np.ndarray | None = None  # diagonal of P in Bloesch's error, shape (n, 15 + 3M)
    b_w: np.ndarray | None = None  # gyro bias, B, rad/s, shape (n, 3)

    @staticmethod
    def from_arrays(z: Mapping[str, np.ndarray]) -> Trajectory:
        return Trajectory(k0=int(z["k0"]), p=z["p"], v=z["v"], R=z["R"], P_vth=z.get("P_vth"), nu=z.get("nu"),
                          S=z.get("S"), P_diag=z.get("P_diag"), b_w=z.get("b_w"))


def truncate(t: Trajectory, n: int) -> Trajectory:
    cut = {f: (None if getattr(t, f) is None else getattr(t, f)[:n])
           for f in ("p", "v", "R", "P_vth", "nu", "S", "P_diag", "b_w")}
    return replace(t, **cut)


def kernel_derivative(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Correlates x along axis 0 with the centered finite-window velocity kernel.
    Args:
        - x: sampled signal, shape (T, d)
        - kernel: centered derivative filter coefficients, shape (K,)
    Returns:
        - dx: band-limited derivative (NaN within len(kernel) // 2 of boundaries), shape (T, d)
    """
    half = len(kernel) // 2
    out = np.full(x.shape, np.nan)
    for j in range(x.shape[1]):
        out[half:-half, j] = np.correlate(x[:, j], kernel, mode="valid")
    return out


def trapezoid_integral(v: np.ndarray, dt: float) -> np.ndarray:
    """
    Integrates rate samples v from 0 via the cumulative trapezoidal rule over step dt.
    Args:
        - v: rate samples, shape (T, d)
        - dt: sample interval, s
    Returns:
        - integral: cumulative trapezoidal integral, shape (T, d)
    """
    out = np.zeros_like(v)
    out[1:] = np.cumsum(0.5 * dt * (v[1:] + v[:-1]), axis=0)
    return out


def attitude_error_world(R_hat: np.ndarray, R_true: np.ndarray) -> np.ndarray:
    r"""
    Evaluates world-frame attitude error \phi_W = \hat R Log(\hat R^\top R) per sample.
    Args:
        - R_hat: estimated attitudes R_WB, shape (n, 3, 3)
        - R_true: ground-truth attitudes R_WB, shape (n, 3, 3)
    Returns:
        - phi_W: world-frame rotation error vectors, rad, shape (n, 3)
    """
    return np.stack([Rh @ so3.log(Rh.T @ Rt) for Rh, Rt in zip(R_hat, R_true)])  # (n, 3)


def body_velocity(traj: Trajectory, truth: Truth, dt: float) -> np.ndarray:
    r"""
    Evaluates band-limited body-frame velocity \hat R^\top (\kappa \star \int \hat v dt).
    Args:
        - traj: estimated trajectory of length n
        - truth: ground truth providing velocity_kernel
        - dt: sample interval, s
    Returns:
        - v_b: band-limited body-frame velocity (NaN near ends), m/s, shape (n, 3)
    """
    v_band = kernel_derivative(trapezoid_integral(traj.v, dt), truth.velocity_kernel)
    return np.einsum("kji,kj->ki", traj.R, v_band)  # (n, 3)


def body_velocity_from_position(traj: Trajectory, truth: Truth) -> np.ndarray:
    r"""
    Evaluates band-limited body-frame velocity \hat R^\top (\kappa \star \hat p) differentiated from position.
    Args:
        - traj: estimated trajectory of length n
        - truth: ground truth providing velocity_kernel
    Returns:
        - v_b: position-derived body-frame velocity (NaN near ends), m/s, shape (n, 3)
    """
    return np.einsum("kji,kj->ki", traj.R, kernel_derivative(traj.p, truth.velocity_kernel))  # (n, 3)


def drift(traj: Trajectory, truth: Truth, spec: EvaluationSpec, dt: float, segment: slice) -> dict:
    """
    Computes yaw- and translation-aligned horizontal and vertical position drift over non-overlapping windows.
    Args:
        - traj: estimated trajectory
        - truth: ground-truth trajectory
        - spec: dataset evaluation constants
        - dt: sample interval, s
        - segment: dataset sample slice [start, stop) to score
    Returns:
        - stats: drift summary dictionary (empty if segment contains no complete window)
    """
    k0 = traj.k0
    win, avg = steps(spec.drift_window_s, dt, "drift_window_s"), steps(spec.yaw_align_s, dt, "yaw_align_s")
    rows = []
    for s in range(max(segment.start, k0), segment.stop - win, win):
        e = s + win
        i, j = s - k0, e - k0
        # the mean yaw offset on the unit circle (a plain mean of angle differences breaks at +-pi)
        dyaw = np.angle(np.mean([
            np.exp(1j * (np.arctan2(Rt[1, 0], Rt[0, 0]) - np.arctan2(Rh[1, 0], Rh[0, 0])))
            for Rt, Rh in zip(truth.R_WB[s : s + avg], traj.R[i : i + avg])
        ]))
        c, sn = np.cos(dyaw), np.sin(dyaw)
        Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
        p_hat = truth.p[s] + Rz @ (traj.p[j] - traj.p[i])
        err = p_hat - truth.p[e]
        dist = float(np.sum(np.linalg.norm(np.diff(truth.p[s : e + 1, :2], axis=0), axis=1)))
        rows.append((dist, float(np.linalg.norm(err[:2])), float(abs(err[2]))))
    if not rows:
        return {}
    rows = np.array(rows)
    moving = rows[:, 0] > spec.drift_min_distance_m
    out = {"windows": int(len(rows)), "horizontal_median_m": float(np.median(rows[:, 1])),
           "horizontal_p90_m": float(np.percentile(rows[:, 1], 90)), "vertical_median_m": float(np.median(rows[:, 2]))}
    if moving.any():
        out["horizontal_per_distance_median"] = float(np.median(rows[moving, 1] / rows[moving, 0]))
    return out


def nees(traj: Trajectory, truth: Truth, spec: EvaluationSpec, dt: float,
         tilt_offset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Evaluates 2-DoF tilt NEES and 3-DoF body-velocity NEES per sample, adding ground-truth measurement noise.
    Args:
        - traj: estimated trajectory with P_vth populated
        - truth: ground-truth trajectory
        - spec: dataset evaluation constants
        - dt: sample interval, s
        - tilt_offset: constant world-frame tilt offset subtracted from tilt error, rad, shape (2,)
    Returns:
        - nees_tilt: 2-DoF tilt NEES per sample, shape (n,)
        - nees_vel: 3-DoF body-velocity NEES per sample, shape (n,)
    """
    k0, n = traj.k0, len(traj.p)
    att_std, vel_std = np.deg2rad(spec.truth_attitude_std_deg), spec.truth_velocity_std_mps
    phi = attitude_error_world(traj.R, truth.R_WB[k0 : k0 + n])
    vb_hat = body_velocity(traj, truth, dt)
    nees_tilt, nees_vel = np.full(n, np.nan), np.full(n, np.nan)
    for j in range(n):
        Rh = traj.R[j]
        P = traj.P_vth[j]
        Ptt = Rh @ P[3:, 3:] @ Rh.T
        e_t = phi[j, :2] - tilt_offset
        nees_tilt[j] = e_t @ np.linalg.solve(Ptt[:2, :2] + att_std**2 * np.eye(2), e_t)
        if not np.isnan(vb_hat[j, 0]):
            J = np.hstack([Rh.T, so3.skew(Rh.T @ traj.v[j])])  # (3, 6)
            Pv = J @ P @ J.T + vel_std**2 * np.eye(3)
            e_v = vb_hat[j] - truth.v_b[k0 + j]
            nees_vel[j] = e_v @ np.linalg.solve(Pv, e_v)
    return nees_tilt, nees_vel


def nis(traj: Trajectory, stance: np.ndarray) -> np.ndarray:
    r"""
    Evaluates 3-DoF contact innovation squared \nu_i^\top S_{ii}^{-1} \nu_i on used stance intervals.
    Args:
        - traj: estimated trajectory with innovations nu and covariance blocks S
        - stance: interval stance mask, shape (T - 1, M)
    Returns:
        - nis: per-contact NIS values (NaN outside used stance), shape (n, M)
    """
    n, contacts = traj.nu.shape[0], traj.nu.shape[1]
    out = np.full((n, contacts), np.nan)
    for j in range(1, n):
        k = traj.k0 + j
        for i in range(contacts):
            if stance[k - 1, i] and not np.isnan(traj.nu[j, i, 0]):
                out[j, i] = traj.nu[j, i] @ np.linalg.solve(traj.S[j, i], traj.nu[j, i])
    return out


def innovation_lag1_correlation(traj: Trajectory, stance: np.ndarray) -> list[float]:
    """
    Computes per-axis lag-1 autocorrelation of Cholesky-whitened stance contact innovations across all legs.
    Args:
        - traj: estimated trajectory with innovations nu and covariance blocks S
        - stance: interval stance mask, shape (T - 1, M)
    Returns:
        - corr: lag-1 correlation coefficients along the 3 body axes, length 3
    """
    n, contacts = traj.nu.shape[0], traj.nu.shape[1]
    pairs = []
    for i in range(contacts):
        z = np.full((n, 3), np.nan)
        for j in range(1, n):
            k = traj.k0 + j
            if stance[k - 1, i] and not np.isnan(traj.nu[j, i, 0]):
                L = np.linalg.cholesky(traj.S[j, i])
                z[j] = np.linalg.solve(L, traj.nu[j, i])
        ok = ~np.isnan(z[1:, 0]) & ~np.isnan(z[:-1, 0])
        pairs.append((z[1:][ok], z[:-1][ok]))
    a = np.concatenate([p[0] for p in pairs])
    b = np.concatenate([p[1] for p in pairs])
    return [float(np.corrcoef(a[:, d], b[:, d])[0, 1]) for d in range(3)]


def tilt_offsets(R_hat: np.ndarray, phi: np.ndarray, every: int) -> np.ndarray:
    r"""
    Fits constant world and body tilt offsets \phi_{W,xy} \approx c_W + [\hat R c_B]_{xy} on stride every.
    Note: Diagnostic upper bound on constant truth misalignment; also absorbs constant estimator tilt bias.
    Args:
        - R_hat: estimated attitudes R_WB, shape (n, 3, 3)
        - phi: world-frame attitude errors, rad, shape (n, 3)
        - every: subsampling stride in samples
    Returns:
        - residual: world-frame tilt error after removing fitted offsets, rad, shape (n, 2)
    """
    # Design matrix A has shape (n, 2, 5)
    A = np.concatenate([np.broadcast_to(np.eye(3)[:2], (len(R_hat), 2, 3))[:, :, :2], R_hat[:, :2, :]], axis=2)
    sol, *_ = np.linalg.lstsq(A[::every].reshape(-1, 5), phi[::every, :2].reshape(-1), rcond=None)
    return phi[:, :2] - np.einsum("kij,j->ki", A, sol)  # (n, 2)


def segments(spec: EvaluationSpec, dt: float) -> dict[str, tuple[int, int]]:
    """
    Converts spec.timeline_s segment bounds from seconds to [start, end) sample indices.
    Args:
        - spec: dataset evaluation constants
        - dt: sample interval, s
    Returns:
        - bounds: mapping from segment name to (start, end) sample indices
    """
    return {name: (steps(a, dt, f"timeline {name}"), steps(b, dt, f"timeline {name}"))
            for name, (a, b) in spec.timeline_s.items()}


def evaluate(traj: Trajectory, truth: Truth, spec: EvaluationSpec, dt: float, stance: np.ndarray | None = None) -> dict:
    """
    Evaluates velocity, attitude, drift, NEES, and NIS metrics across all timeline segments and overall.
    Args:
        - traj: estimated trajectory
        - truth: ground-truth trajectory
        - spec: dataset evaluation constants
        - dt: sample interval, s
        - stance: optional interval stance mask for NIS, shape (T - 1, M)
    Returns:
        - metrics: nested dictionary of overall and per-segment evaluation metrics
    """
    k0, n = traj.k0, len(traj.p)
    k = np.arange(k0, k0 + n)
    vb_hat = body_velocity(traj, truth, dt)
    vb_pos = body_velocity_from_position(traj, truth)
    phi = attitude_error_world(traj.R, truth.R_WB[k0 : k0 + n])
    rest = slice(0, steps(spec.tilt_offset_s, dt, "tilt_offset_s"))
    tilt_offset = phi[rest, :2].mean(axis=0)
    tilt_cal = np.rad2deg(tilt_offsets(traj.R, phi, steps(spec.tilt_two_offset_every_s, dt, "tilt_two_offset_every_s")))
    nees_t, nees_v = nees(traj, truth, spec, dt, tilt_offset) if traj.P_vth is not None else (None, None)
    nis_contacts = nis(traj, stance) if (traj.nu is not None and stance is not None) else None
    parts = {"all": (k0, k0 + n)}
    for name, (a, b) in segments(spec, dt).items():
        a, b = max(a, k0), min(b, k0 + n)
        if b - a > 2 * len(truth.velocity_kernel):
            parts[name] = (a, b)
    out = {"tilt_offset_deg": np.rad2deg(tilt_offset).tolist()}
    for name, (a, b) in parts.items():
        sel = (k >= a) & (k < b)
        ev = vb_hat[sel] - truth.v_b[a:b]
        ok = ~np.isnan(ev[:, 0])
        ep = vb_pos[sel] - truth.v_b[a:b]
        okp = ~np.isnan(ep[:, 0])
        tilt = np.rad2deg(phi[sel, :2] - tilt_offset)
        m = {
            "vel_body_rmse": np.sqrt(np.mean(ev[ok] ** 2, axis=0)).tolist(),
            "vel_body_rmse_norm": float(np.sqrt(np.mean(np.sum(ev[ok] ** 2, axis=1)))),
            "vel_body_from_position_rmse_norm": float(np.sqrt(np.mean(np.sum(ep[okp] ** 2, axis=1)))),
            "tilt_rmse_deg": np.sqrt(np.mean(tilt**2, axis=0)).tolist(),
            "tilt_rmse_deg_two_offsets_removed": np.sqrt(np.mean(tilt_cal[sel] ** 2, axis=0)).tolist(),
            "yaw_change_deg": float(np.rad2deg(phi[sel][-1, 2] - phi[sel][0, 2])),
            "drift": drift(traj, truth, spec, dt, slice(a, b)),
        }
        if nees_t is not None:
            m["nees_tilt_mean"] = float(np.nanmean(nees_t[sel]))
            m["nees_vel_mean"] = float(np.nanmean(nees_v[sel]))
        if nis_contacts is not None:
            vals = nis_contacts[sel][~np.isnan(nis_contacts[sel])]
            if len(vals):
                m["nis_mean"] = float(vals.mean())
                m["nis_median"] = float(np.median(vals))
                m["nis_count"] = int(len(vals))
        out[name] = m
    if traj.nu is not None and stance is not None:
        out["innovation_lag1_corr"] = innovation_lag1_correlation(traj, stance)
    return out


def tilt_nees_two_offsets(traj: Trajectory, truth: Truth, spec: EvaluationSpec, dt: float, sel: np.ndarray) -> float:
    """
    Computes mean 2-DoF tilt NEES on subsampled selected indices after removing fitted world and body tilt offsets.
    Args:
        - traj: estimated trajectory with P_vth populated
        - truth: ground-truth trajectory
        - spec: dataset evaluation constants
        - dt: sample interval, s
        - sel: boolean sample selection mask, shape (n,)
    Returns:
        - nees_mean: mean subsampled 2-DoF tilt NEES
    """
    k0, n = traj.k0, len(traj.p)
    phi = attitude_error_world(traj.R, truth.R_WB[k0 : k0 + n])
    e = tilt_offsets(traj.R, phi, steps(spec.tilt_two_offset_every_s, dt, "tilt_two_offset_every_s"))
    att_std = np.deg2rad(spec.truth_attitude_std_deg)
    every = steps(spec.tilt_nees_two_offset_every_s, dt, "tilt_nees_two_offset_every_s")
    out = []
    for j in np.flatnonzero(sel)[::every]:
        Rh = traj.R[j]
        Ptt = Rh @ traj.P_vth[j][3:, 3:] @ Rh.T
        out.append(e[j] @ np.linalg.solve(Ptt[:2, :2] + att_std**2 * np.eye(2), e[j]))
    return float(np.mean(out))


def solver_numbers(seconds: np.ndarray, iterations: np.ndarray, status: np.ndarray, success: np.ndarray) -> dict:
    """
    Summarizes per-step window solver runtime (ms), iteration counts, failure counts, and status histogram.
    Args:
        - seconds: solver wall time per step, s, shape (n,)
        - iterations: solver iteration count per step, shape (n,)
        - status: solver termination status string per step, shape (n,)
        - success: solver convergence flag per step, shape (n,)
    Returns:
        - stats: solver summary dictionary (values None for filters with zero iterations)
    """
    if not np.any(iterations):
        return dict.fromkeys(("ms", "ms_mean", "ms99", "ms_max", "it", "it_max", "failures", "status"))
    names, counts = np.unique(status, return_counts=True)
    return {"ms": float(1e3 * np.median(seconds)), "ms_mean": float(1e3 * np.mean(seconds)),
            "ms99": float(1e3 * np.percentile(seconds, 99)), "ms_max": float(1e3 * np.max(seconds)),
            "it": float(np.mean(iterations)), "it_max": int(np.max(iterations)), "failures": int(np.sum(~success)),
            "status": {str(n): int(c) for n, c in zip(names, counts)}}


def summarize(traj: Trajectory, truth: Truth, spec: EvaluationSpec, dt: float, stance: np.ndarray) -> dict:
    """
    Computes headline accuracy, drift, consistency, and bias-range numbers over the full run and first_part_s prefix.
    Args:
        - traj: estimated trajectory with P_diag and b_w populated
        - truth: ground-truth trajectory
        - spec: dataset evaluation constants
        - dt: sample interval, s
        - stance: interval stance mask, shape (T - 1, M)
    Returns:
        - summary: flat dictionary of headline report metrics
    """
    trot = spec.results_segment
    first = steps(spec.first_part_s, dt, "first_part_s") + 1
    settle = steps(spec.bias_settle_s, dt, "bias_settle_s")
    full = evaluate(traj, truth, spec, dt, stance)
    part = evaluate(truncate(traj, first), truth, spec, dt, stance)
    k = np.arange(traj.k0, traj.k0 + len(traj.p))
    a, b = segments(spec, dt)[trot]
    tr, head = full[trot], part.get(trot)
    P_diag, b_w = traj.P_diag, traj.b_w
    return dict(
        vel_all=100 * full["all"]["vel_body_rmse_norm"], vel_trot=100 * tr["vel_body_rmse_norm"],
        tilt_trot=tr["tilt_rmse_deg"], tilt2_all=full["all"]["tilt_rmse_deg_two_offsets_removed"],
        nees_tilt=tr["nees_tilt_mean"], nees_vel=tr["nees_vel_mean"],
        nees_tilt_2off=tilt_nees_two_offsets(traj, truth, spec, dt, (k >= a) & (k < b)),
        nis=tr.get("nis_mean"), nis_med=tr.get("nis_median"),
        hdrift=100 * tr["drift"]["horizontal_per_distance_median"],
        vdrift=100 * full["all"]["drift"]["vertical_median_m"],
        yaw=full["all"]["yaw_change_deg"], yaw_sd=float(np.degrees(np.sqrt(P_diag[-1, 8]))),
        bwz_end=1e3 * b_w[-1, 2], bwz_lo=1e3 * b_w[settle:, 2].min(), bwz_hi=1e3 * b_w[settle:, 2].max(),
        z_end=100 * float(traj.p[-1, 2] - truth.p[traj.k0 + len(traj.p) - 1, 2]),
        k12_vel=100 * head["vel_body_rmse_norm"] if head else None, k12_tilt=head["tilt_rmse_deg"] if head else None,
        k12_nees_tilt=head["nees_tilt_mean"] if head else None, k12_yaw=part["all"]["yaw_change_deg"],
        k12_bwz=1e3 * b_w[first - 1, 2],
    )
