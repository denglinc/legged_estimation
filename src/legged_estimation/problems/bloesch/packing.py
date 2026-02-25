r"""
Stage parameter packing for Bloesch's sliding-window MHE (Fatrop and acados back-ends).

Because Q_B couples only (p_i, v_i, b_{a,i}) per axis and (\theta, b_\omega) via \Gamma_{2,3} while slip densities are
diagonal, its Cholesky whitener has zero fill-in with 39 + 3 * m structural non-zeros. Kinematic whiteners are packed
over the lower triangle of all m contacts.
"""

from __future__ import annotations

import numpy as np

from legged_estimation.models.bloesch import state as bs
from legged_estimation.problems.bloesch.window import BloeschWindow
from legged_estimation.problems.whitening import on_all_contacts


def transition_pattern(m: int) -> np.ndarray:
    """
    Computes the (row, col) index pairs of the 39 + 3 * m structural non-zeros of Q_B^{-1/2}.
    Args:
        - m: number of contacts
    Returns:
        - pattern: structural (row, col) index pairs, shape (39 + 3 * m, 2)
    """
    feet = 9
    b_a, b_w = feet + 3 * m, feet + 3 * m + 3
    groups = [[i, 3 + i, b_a + i] for i in range(3)] + [[6, 7, 8, b_w, b_w + 1, b_w + 2]] + [[r] for r in range(feet,
                                                                                                                b_a)]
    return np.array([(r, c) for g in groups for a, r in enumerate(g) for c in g[: a + 1]])


def window_scale(window: BloeschWindow) -> np.ndarray:
    r"""
    Computes the shared per-coordinate increment scale s_i = median_k(\Lambda^k_{ii})^{-1/2} across window nodes (1.0
    where median diagonal Gauss-Newton curvature is zero).
    Args:
        - window: BloeschWindow at current reference states
    Returns:
        - scale: per-coordinate increment scale vector, shape (15 + 3 * m,)
    """
    d = bs.dim(window.nodes[0].m)
    curvature = np.zeros((len(window.nodes), d))  # (n, 15 + 3 * m)
    for b in window.linearize():
        for node, J in zip(b.nodes, b.J, strict=True):
            curvature[node] += np.sum(J**2, axis=0)
    median = np.median(curvature, axis=0)
    out = np.ones(d)
    positive = median > 0.0
    out[positive] = 1.0 / np.sqrt(median[positive])
    return out


def compact_whitener(W: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """
    Extracts structural whitener entries at pattern (row, col) positions after verifying all other entries vanish.
    Args:
        - W: transition whitener matrix, shape (k, k)
        - pattern: structural (row, col) index pairs, shape (q, 2)
    Returns:
        - wf: structural whitener entries, shape (q,)
    Raises:
        - ValueError: if any entry outside pattern is non-zero
    """
    outside = np.ones(W.shape, dtype=bool)
    outside[pattern[:, 0], pattern[:, 1]] = False
    if np.any(W[outside] != 0.0):
        raise ValueError("a transition's whitener has entries outside the structural pattern of Q_B")
    return W[pattern[:, 0], pattern[:, 1]]


def stage_layout(m: int) -> dict[str, slice]:
    """
    Returns slice offsets for each field (x0, x1, imu, wf, y, wy, s) in a per-stage parameter vector.
    Args:
        - m: number of contacts
    Returns:
        - layout: mapping from field name to slice into the stage parameter vector
    """
    sizes = (("x0", bs.packed(m)), ("x1", bs.packed(m)), ("imu", 7), ("wf", len(transition_pattern(m))), ("y", 3 * m),
             ("wy", 3 * m * (3 * m + 1) // 2), ("s", bs.dim(m)))
    out, start = {}, 0
    for name, size in sizes:
        out[name] = slice(start, start + size)
        start += size
    return out


def stage_parameters(window: BloeschWindow, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Packs a BloeschWindow into per-stage and global arrival parameter arrays for OCP back-ends.
    Args:
        - window: BloeschWindow to pack
        - scale: positive increment scale vector (\delta = s \circ z), shape (15 + 3 * m,)
    Returns:
        - P: per-stage parameter matrix, shape (n, stage_dim)
        - p_global: global arrival vector [anchor, W_0 col-major, c_0],
          shape (21 + 3 * m + (15 + 3 * m) * (16 + 3 * m) + 15 + 3 * m,)
    Raises:
        - ValueError: if scale shape/positivity, arrival row count, whitener sparsity, or finiteness checks fail
    """
    m, n = window.nodes[0].m, len(window.nodes)
    d = bs.dim(m)
    if np.shape(scale) != (d,) or not np.all(np.asarray(scale) > 0.0):
        raise ValueError(f"the scale needs {d} positive entries, got shape {np.shape(scale)}")
    a = window.arrival
    if a.W0.shape[0] != d:
        raise ValueError(f"an arrival of {a.W0.shape[0]} rows does not fit the stages' {d}")
    layout, pattern = stage_layout(m), transition_pattern(m)
    P = np.zeros((n, layout["s"].stop))
    P[:, layout["s"]] = scale
    for k, x in enumerate(window.nodes):
        P[k, layout["x0"]] = x.pack()
        f = window.kin[k]
        if f is not None:
            P[k, layout["y"]] = f.y.ravel()
            P[k, layout["wy"]] = on_all_contacts(f.W, f.legs, m)
    for k, t in enumerate(window.trans):
        P[k, layout["x1"]] = window.nodes[k + 1].pack()
        P[k, layout["imu"]] = np.concatenate([t.a, t.w, [t.dt]])
        P[k, layout["wf"]] = compact_whitener(np.array(t.W), pattern)
    p_global = np.concatenate([a.anchor.pack(), a.W0.ravel(order="F"), a.c0])
    if not np.all(np.isfinite(P)) or not np.all(np.isfinite(p_global)):
        raise ValueError("the packed window is not finite")
    return P, p_global

