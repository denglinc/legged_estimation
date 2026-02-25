"""
Fixed-size M-slot state layout for code-generated OCP back-ends (Fatrop and acados) on Hartley's variable-contact
window:

    packed:  [R_WB row-major (9), v, p, M contact slots, b_w, b_a], length 21 + 3 * M
    tangent: [R, v, p, M contact slots, b_w, b_a], length 15 + 3 * M

Inactive slots hold the base position with zero factor weight and unit regularization on their increments, reproducing
the variable-dimension window solution while keeping every stage fixed-size. Windows are translated to place the oldest
base at the origin before solving and translated back afterward.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from legged_estimation.models.hartley import state as hs
from legged_estimation.problems.arrival import SqrtArrival
from legged_estimation.problems.hartley.factors import Transition
from legged_estimation.problems.hartley.window import HartleyWindow
from legged_estimation.problems.protocol import FactorBlock
from legged_estimation.problems.whitening import on_all_contacts

BASE_COLUMNS = 9  # (R, v, p) of a tangent


def slot_count(window: HartleyWindow) -> int:
    """
    Infers the total robot contact count M from the first non-empty kinematic factor in window.
    Args:
        - window: HartleyWindow containing at least one kinematic factor
    Returns:
        - slots: total number of robot contacts M
    """
    for f in window.kin:
        if f is not None:
            return len(f.y)
    raise ValueError("a window without any kinematic factor does not say how many contacts the robot has")


def slot_index(x: hs.State, slots: int) -> list[int]:
    """
    Maps each coordinate of x's tangent increment into the fixed (15 + 3 * slots)-dimensional slot tangent.
    Args:
        - x: Hartley state
        - slots: total number of robot contact slots M
    Returns:
        - indices: list of 15 + 3 * x.m slot-tangent coordinate indices
    """
    return [*range(BASE_COLUMNS), *[BASE_COLUMNS + 3 * leg + r for leg in x.legs for r in range(3)],
            *range(BASE_COLUMNS + 3 * slots, BASE_COLUMNS + 3 * slots + 6)]


def pack_state(x: hs.State, slots: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Packs state x into the fixed M-slot layout (filling inactive slots with base position p) and builds its active mask.
    Args:
        - x: Hartley state
        - slots: total number of robot contact slots M
    Returns:
        - z: slot-packed state vector, shape (21 + 3 * slots,)
        - mask: active slot indicator (1.0 if in state, 0.0 otherwise), shape (slots,)
    """
    z = np.empty(21 + 3 * slots)
    z[:9], z[9:12], z[12:15] = x.R_WB.ravel(), x.v, x.p
    z[15 : 15 + 3 * slots] = np.tile(x.p, slots)
    z[15 + 3 * slots : 18 + 3 * slots], z[18 + 3 * slots :] = x.b_w, x.b_a
    mask = np.zeros(slots)
    for j, leg in enumerate(x.legs):
        z[15 + 3 * leg : 18 + 3 * leg], mask[leg] = x.feet[j], 1.0
    return z, mask


def _transition_blocks(t: Transition, slots: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Extracts packed lower-triangular entries of a transition whitener's 15x15 base-bias block and per-slot 3x3 blocks.
    Args:
        - t: transition factor
        - slots: total number of robot contact slots M
    Returns:
        - wbb: packed lower triangle of 15x15 base-and-bias whitener block, shape (120,)
        - wf: packed lower triangles of 3x3 per-slot whitener blocks, shape (6 * slots,)
    """
    k = len(t.legs)
    bb = [*range(BASE_COLUMNS), *range(BASE_COLUMNS + 3 * k, BASE_COLUMNS + 3 * k + 6)]
    W = np.array(t.W)
    Wbb = W[np.ix_(bb, bb)]
    inside = np.zeros(W.shape, dtype=bool)
    inside[np.ix_(bb, bb)] = True
    wf = np.zeros((slots, 6))
    lower3 = np.tril_indices(3)
    for q, leg in enumerate(t.legs):
        rows = np.arange(BASE_COLUMNS + 3 * q, BASE_COLUMNS + 3 * q + 3)
        wf[leg] = W[np.ix_(rows, rows)][lower3]
        inside[np.ix_(rows, rows)] = np.tri(3, dtype=bool)
    if np.any(W[~inside] != 0.0) or np.any(np.triu(Wbb, 1) != 0.0):
        raise ValueError("a transition's whitener couples a contact with the base, or is not lower triangular")
    return Wbb[np.tril_indices(15)], wf.ravel()


def _at_its_oldest_base(window: HartleyWindow) -> tuple[HartleyWindow, np.ndarray]:
    """
    Translates window by -p_0 so the oldest node's base sits at the origin.
    Args:
        - window: HartleyWindow with kinematic_linearization == "current"
    Returns:
        - moved: translated HartleyWindow
        - t: applied translation vector -p_0 in m, shape (3,)
    Raises:
        - ValueError: if kinematic_linearization is not "current"
    """
    if window.kinematic_linearization != "current":
        raise ValueError("Fatrop and acados solve kinematic_linearization current only")
    t = -window.nodes[0].p
    return window.translate(t), np.array(t)


def _arrival_on_slots(a: SqrtArrival, slots: int) -> np.ndarray:
    """
    Embeds an arrival factor's square-root information W_0 into the fixed (15 + 3 * slots)-column slot tangent.
    Args:
        - a: square-root arrival factor
        - slots: total number of robot contact slots M
    Returns:
        - W0: slot-embedded arrival information matrix, shape (r, 15 + 3 * slots)
    """
    columns = slot_index(a.anchor, slots)
    W0 = np.zeros((len(a.c0), 15 + 3 * slots))
    W0[:, [columns[i] for i in a.S0]] = a.W0
    return W0


def window_scale(window: HartleyWindow, slots: int) -> np.ndarray:
    r"""
    Computes per-node per-slot increment scales s_{k,i} = \Lambda_{k,ii}^{-1/2} (1.0 on inactive slots and zero
    diagonal curvature).
    Args:
        - window: HartleyWindow at current states
        - slots: total number of robot contact slots M
    Returns:
        - scale: per-node slot increment scale matrix, shape (n, 15 + 3 * slots)
    """
    curvature = [np.zeros(d) for d in window.tangent_dims]
    for b in window.linearize():
        for node, J in zip(b.nodes, b.J, strict=True):
            curvature[node] += np.sum(J**2, axis=0)
    out = np.ones((len(window.nodes), 15 + 3 * slots))
    for k, (x, h) in enumerate(zip(window.nodes, curvature, strict=True)):
        positive = h > 0.0
        out[k, np.array(slot_index(x, slots))[positive]] = 1.0 / np.sqrt(h[positive])
    return out


def stage_layout(m: int) -> dict[str, slice]:
    """
    Returns slice offsets for each field (x0, x1, imu, wbb, wf, y, wy, s0, s1, free) in a stage parameter vector.
    Args:
        - m: total number of robot contact slots
    Returns:
        - layout: mapping from field name to slice into the stage parameter vector
    """
    n, z = 15 + 3 * m, 21 + 3 * m
    sizes = (("x0", z), ("x1", z), ("imu", 7), ("wbb", 120), ("wf", 6 * m), ("y", 3 * m),
             ("wy", 3 * m * (3 * m + 1) // 2), ("s0", n), ("s1", n), ("free", m))
    out, start = {}, 0
    for name, size in sizes:
        out[name] = slice(start, start + size)
        start += size
    return out


@dataclass(frozen=True)
class SlotStages:
    """Pre-packed static stage parameters, arrival information, and scaling of a base-centered HartleyWindow."""

    window: HartleyWindow  # base-centered window
    translation: np.ndarray  # applied world translation -p_0 in m, shape (3,)
    slots: int  # total number of robot contacts M
    parameters: np.ndarray  # static per-stage parameters (states filled per iteration), shape (n, stage_dim)
    W0: np.ndarray  # padded arrival Jacobian on slot tangent, shape (15 + 3 * slots, 15 + 3 * slots)
    scale: np.ndarray  # per-node slot increment scale, shape (n, 15 + 3 * slots)


def slot_stages(window: HartleyWindow) -> SlotStages:
    """
    Translates window to its oldest base and packs static stage parameters and initial curvature scaling.
    Args:
        - window: HartleyWindow with kinematic_linearization == "current"
    Returns:
        - stages: pre-packed SlotStages container
    Raises:
        - ValueError: if kinematic_linearization != "current" or packed parameters are non-finite
    """
    moved, t = _at_its_oldest_base(window)
    slots = slot_count(window)
    layout = stage_layout(slots)
    n, d = len(moved.nodes), 15 + 3 * slots
    scale = window_scale(moved, slots)
    P = np.zeros((n, layout["free"].stop))
    P[:, layout["s0"]] = scale
    P[:-1, layout["s1"]] = scale[1:]
    for k, f in enumerate(moved.kin):
        P[k, layout["free"]] = 1.0 - pack_state(moved.nodes[k], slots)[1]
        if f is not None:
            P[k, layout["y"]] = f.y.ravel()
            P[k, layout["wy"]] = on_all_contacts(f.W, f.legs, slots)
    for k, t_j in enumerate(moved.trans):
        P[k, layout["imu"]] = np.concatenate([t_j.a, t_j.w, [t_j.dt]])
        P[k, layout["wbb"]], P[k, layout["wf"]] = _transition_blocks(t_j, slots)
    W0 = np.zeros((d, d))
    rows = _arrival_on_slots(moved.arrival, slots)
    W0[: len(rows)] = rows
    if not np.all(np.isfinite(P)) or not np.all(np.isfinite(W0)):
        raise ValueError("the packed window is not finite")
    return SlotStages(moved, t, slots, P, W0, scale)


def stage_states(stages: SlotStages, window: HartleyWindow, blocks: list[FactorBlock]) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Fills current packed node states and arrival residual into stage parameters for one Gauss-Newton iteration.
    Args:
        - stages: pre-packed SlotStages from slot_stages
        - window: current base-centered HartleyWindow iterate
        - blocks: current factor linearization of window (arrival block first)
    Returns:
        - P: updated per-stage parameter matrix, shape (n, stage_dim)
        - p_global: global arrival vector [e_0, W_0 col-major], shape (d + d * d,)
    """
    layout = stage_layout(stages.slots)
    P = stages.parameters.copy()
    packed = np.array([pack_state(x, stages.slots)[0] for x in window.nodes])  # (n, 21 + 3 * slots)
    P[:, layout["x0"]] = packed
    P[:-1, layout["x1"]] = packed[1:]
    d = 15 + 3 * stages.slots
    e0 = np.zeros(d)
    e0[: len(blocks[0].e)] = blocks[0].e
    return P, np.concatenate([e0, stages.W0.ravel(order="F")])


def moved_back(window: HartleyWindow, solved: HartleyWindow, translation: np.ndarray) -> HartleyWindow:
    """
    Translates solved base-centered node states back to the original world frame of window.
    Args:
        - window: original world-frame HartleyWindow
        - solved: solved base-centered HartleyWindow
        - translation: translation vector applied before solving in m, shape (3,)
    Returns:
        - out: world-frame HartleyWindow at the solved node states
    """
    return replace(window, nodes=tuple(hs.translate(x, -translation) for x in solved.nodes))
