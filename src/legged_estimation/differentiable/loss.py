r"""
Differentiable observable-subspace calibration loss and gauge-orthogonal log-variance parameterization.
Scores band-limited body velocity error e_v = \hat R^\top (\kappa \star \int \hat v dt) - v_b and offset-removed
world tilt error e_t normalized by (\sigma_v, \sigma_t), projecting out the scale-invariant (1, ..., 1) direction
and recovering overall covariance scale via NEES bisection.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legged_estimation.differentiable import lie


class Truth(NamedTuple):
    """Ground-truth attitude, band-limited body velocity, and FIR derivative kernel for a run."""

    R: jnp.ndarray  # attitude, (n, 3, 3)
    v_b: jnp.ndarray  # body velocity, m/s, (n, 3)
    kernel: jnp.ndarray  # the truth's derivative kernel, (K,)


class Rows(NamedTuple):
    """Static sample index arrays selecting scored velocity, scored tilt, and initial tilt-offset rows."""

    velocity: np.ndarray  # rows whose band-limited velocity is scored
    tilt: np.ndarray  # rows whose tilt is scored
    offset: np.ndarray  # the run's first tilt_offset rows, whose mean tilt is removed


def trapezoid_integral(v: jnp.ndarray, dt: float) -> jnp.ndarray:
    """
    Integrates a uniformly sampled signal from zero using the trapezoidal rule.
    Args:
        - v: sampled rate trajectory, shape (n, d)
        - dt: sample period in s
    Returns:
        - x: cumulative trapezoidal integral starting at zero, shape (n, d)
    """
    steps = jnp.cumsum(0.5 * dt * (v[1:] + v[:-1]), axis=0)
    return jnp.concatenate([jnp.zeros((1, v.shape[1])), steps])


def body_velocity(v: jnp.ndarray, R: jnp.ndarray, kernel: jnp.ndarray, dt: float) -> jnp.ndarray:
    r"""
    Evaluates band-limited body velocity \hat R^\top (\kappa \star \int \hat v dt) on interior valid rows.
    Args:
        - v: estimated world velocity in m/s, shape (n, 3)
        - R: estimated attitude R_WB, shape (n, 3, 3)
        - kernel: symmetric odd-length derivative FIR kernel, shape (K,)
        - dt: sample period in s
    Returns:
        - v_b: band-limited body velocity on valid interior samples, shape (n - K + 1, 3)
    """
    x = trapezoid_integral(v, dt)
    K = kernel.shape[0]
    half = K // 2
    n = x.shape[0]
    windows = jnp.stack([x[i:n - K + 1 + i] for i in range(K)], axis=0)  # (K, n - K + 1, 3)
    band = jnp.einsum("k,kjd->jd", kernel, windows)  # (n - K + 1, 3)
    return jnp.einsum("kji,kj->ki", R[half:n - half], band)  # (n - K + 1, 3)


def attitude_error_world(R_hat: jnp.ndarray, R_true: jnp.ndarray) -> jnp.ndarray:
    r"""
    Evaluates world-frame rotation error \phi_W = \hat R Log(\hat R^\top R) per sample.
    Args:
        - R_hat: estimated attitudes R_WB, shape (n, 3, 3)
        - R_true: ground-truth attitudes R_WB, shape (n, 3, 3)
    Returns:
        - phi_W: world-frame rotation error vectors in rad, shape (n, 3)
    """
    return jax.vmap(lambda Rh, Rt: Rh @ lie.log(Rh.T @ Rt))(R_hat, R_true)  # (n, 3)


def errors(v: jnp.ndarray, R: jnp.ndarray, truth: Truth, rows: Rows, dt: float) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Computes band-limited body velocity errors on rows.velocity and offset-corrected tilt errors on rows.tilt.
    Args:
        - v: estimated world velocity in m/s, shape (n, 3)
        - R: estimated attitude R_WB, shape (n, 3, 3)
        - truth: ground-truth trajectory and derivative kernel
        - rows: scored velocity, scored tilt, and tilt-offset index arrays
        - dt: sample period in s
    Returns:
        - e_v: body velocity error in m/s, shape (n_vel, 3)
        - e_t: roll/pitch world tilt error in rad, shape (n_tilt, 2)
    """
    half = truth.kernel.shape[0] // 2
    vb = body_velocity(v, R, truth.kernel, dt)
    e_v = vb[rows.velocity - half] - truth.v_b[rows.velocity]
    phi = attitude_error_world(R, truth.R)
    offset = jnp.mean(phi[rows.offset, :2], axis=0)  # (2,)
    return e_v, phi[rows.tilt, :2] - offset


def residuals(v: jnp.ndarray, R: jnp.ndarray, truth: Truth, rows: Rows, dt: float, sigma_v: float,
              sigma_t: float) -> jnp.ndarray:
    """
    Stacks normalized velocity and tilt residuals (e_v / sigma_v, e_t / sigma_t) into a 1D vector.
    Args:
        - v: estimated world velocity in m/s, shape (n, 3)
        - R: estimated attitude R_WB, shape (n, 3, 3)
        - truth: ground-truth trajectory and derivative kernel
        - rows: scored velocity, scored tilt, and tilt-offset index arrays
        - dt: sample period in s
        - sigma_v: velocity standard deviation in m/s
        - sigma_t: tilt standard deviation in rad
    Returns:
        - r: flattened normalized residual vector, shape (3 * n_vel + 2 * n_tilt,)
    """
    e_v, e_t = errors(v, R, truth, rows, dt)
    return jnp.concatenate([(e_v / sigma_v).reshape(-1), (e_t / sigma_t).reshape(-1)])


def gauge_basis(p: int) -> np.ndarray:
    """
    Constructs an orthonormal basis for the subspace of R^p orthogonal to (1, ..., 1).
    Args:
        - p: number of trained log-variance coordinates (p >= 2)
    Returns:
        - B: column-orthonormal basis matrix, shape (p, p - 1)
    """
    Q, _ = np.linalg.qr(np.concatenate([np.ones((p, 1)), np.eye(p)[:, : p - 1]], axis=1))
    return Q[:, 1:]


class Parameterization(NamedTuple):
    r"""Affine log-variance subspace \theta(\phi) = \theta_0 + E B \phi over trained indices and gauge basis B."""

    theta0: np.ndarray  # every log-variance at the start, (P,)
    trained: np.ndarray  # the indices trained, (p,)
    basis: np.ndarray  # (p, q): the gauge basis, or the identity when the scale is pinned by a held one

    def theta(self, phi: jnp.ndarray) -> jnp.ndarray:
        r"""
        Evaluates full log-variances \theta = \theta_0 + E B \phi from reduced coordinates \phi.
        Args:
            - phi: reduced optimization coordinates, shape (q,)
        Returns:
            - theta: full log-variance vector, shape (P,)
        """
        return jnp.asarray(self.theta0).at[self.trained].add(jnp.asarray(self.basis) @ phi)

    def directions(self) -> np.ndarray:
        """
        Embeds the q basis columns into the full P-dimensional log-variance tangent space as rows.
        Returns:
            - dirs: embedded tangent direction rows (B^T E^T), shape (q, P)
        """
        out = np.zeros((self.basis.shape[1], len(self.theta0)))
        out[:, self.trained] = np.asarray(self.basis).T
        return out


def parameterization(theta0: np.ndarray, trained: list[int] | None = None,
                     gauge: bool | None = None) -> Parameterization:
    """
    Builds an affine log-variance Parameterization over selected indices with optional common-scale projection.
    Args:
        - theta0: initial full log-variance vector, shape (P,)
        - trained: indices of trained log-variances (defaults to all P indices)
        - gauge: whether to project out the common scale (1, ..., 1) (defaults to True when trained is None)
    Returns:
        - param: configured affine Parameterization
    """
    theta0 = np.asarray(theta0, dtype=float)
    idx = np.arange(len(theta0)) if trained is None else np.asarray(trained, dtype=int)
    if gauge is None:
        gauge = trained is None
    if len(idx) == 0:
        raise ValueError("at least one log-variance must be trained")
    if gauge and len(idx) < 2:
        raise ValueError("gauge projection requires at least two trained log-variances")
    return Parameterization(theta0, idx, gauge_basis(len(idx)) if gauge else np.eye(len(idx)))


def scale_by_nees(e: np.ndarray, S: np.ndarray, truth_cov: np.ndarray, dof: int) -> float:
    r"""
    Solves for the global covariance multiplier s such that mean_k e_k^\top (s S_k + \Sigma_t)^{-1} e_k = dof.
    Args:
        - e: error vectors across scored samples, shape (n, d)
        - S: unscaled estimator error covariances (at s = 1), shape (n, d, d)
        - truth_cov: ground-truth error covariance \Sigma_t, shape (d, d)
        - dof: target degrees of freedom d
    Returns:
        - s: positive scalar variance multiplier
    """
    def mean_nees(log_s: float) -> float:
        C = np.exp(log_s) * S + truth_cov  # (n, d, d)
        return float(np.mean(np.einsum("ki,ki->k", e, np.linalg.solve(C, e[..., None])[..., 0])))

    lo, hi = -30.0, 30.0
    n_lo, n_hi = mean_nees(lo), mean_nees(hi)
    if not (n_hi <= dof <= n_lo):
        raise ValueError(f"target NEES {dof} lies outside [{n_hi:.3g}, {n_lo:.3g}] for log scale in [{lo}, {hi}]")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mean_nees(mid) > dof:
            lo = mid
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))
