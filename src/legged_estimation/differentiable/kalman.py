r"""
Fixed-shape JAX Kalman covariance operations with inactive contact rows masked to zero Jacobian/innovation and unit
noise covariance so every scan step maintains static shapes while matching active-only Joseph updates.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def predict_covariance(P: jnp.ndarray, F: jnp.ndarray, Q: jnp.ndarray) -> jnp.ndarray:
    r"""
    Evaluates the prior covariance F P F^\top + Q without symmetrization.
    Args:
        - P: posterior covariance, shape (d, d)
        - F: error-state transition matrix, shape (d, d)
        - Q: discrete process noise covariance, shape (d, d)
    Returns:
        - P_prior: predicted covariance, shape (d, d)
    """
    return F @ P @ F.T + Q


def masked(H: jnp.ndarray, nu: jnp.ndarray, R: jnp.ndarray, rows: jnp.ndarray) -> tuple[jnp.ndarray, ...]:
    """
    Decouples unused measurement rows by zeroing H and nu and setting inactive blocks of R to the identity.
    Args:
        - H: full measurement Jacobian, shape (r, d)
        - nu: full innovation vector, shape (r,)
        - R: full measurement noise covariance, shape (r, r)
        - rows: boolean active-row mask, shape (r,)
    Returns:
        - H_mask: masked measurement Jacobian, shape (r, d)
        - nu_mask: masked innovation vector, shape (r,)
        - R_mask: block-decoupled measurement noise covariance, shape (r, r)
    """
    both = rows[:, None] & rows[None, :]  # (r, r)
    return (jnp.where(rows[:, None], H, 0.0), jnp.where(rows, nu, 0.0),
            jnp.where(both, R, 0.0) + jnp.diag(jnp.where(rows, 0.0, 1.0)))


def gain(P: jnp.ndarray, H: jnp.ndarray, R: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    r"""
    Evaluates the Kalman gain K = P H^\top S^{-1}, innovation covariance S = H P H^\top + R, and SPD check flag.
    Args:
        - P: prior covariance, shape (d, d)
        - H: measurement Jacobian, shape (r, d)
        - R: measurement noise covariance, shape (r, r)
    Returns:
        - K: Kalman gain, shape (d, r)
        - S: innovation covariance, shape (r, r)
        - ok: boolean flag indicating Cholesky factorization of S succeeded, shape ()
    """
    S = H @ P @ H.T + R  # (r, r)
    ok = jnp.all(jnp.isfinite(jnp.linalg.cholesky(jax.lax.stop_gradient(S))))
    return jnp.linalg.solve(S, H @ P).T, S, ok


def joseph(P: jnp.ndarray, K: jnp.ndarray, H: jnp.ndarray, R: jnp.ndarray) -> jnp.ndarray:
    r"""
    Evaluates the symmetrized Joseph-form posterior covariance (I - K H) P (I - K H)^\top + K R K^\top.
    Args:
        - P: prior covariance, shape (d, d)
        - K: Kalman gain, shape (d, r)
        - H: measurement Jacobian, shape (r, d)
        - R: measurement noise covariance, shape (r, r)
    Returns:
        - P_post: symmetrized posterior covariance, shape (d, d)
    """
    I_KH = jnp.eye(P.shape[0]) - K @ H
    out = I_KH @ P @ I_KH.T + K @ R @ K.T
    return 0.5 * (out + out.T)
