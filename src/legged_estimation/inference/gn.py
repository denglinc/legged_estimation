"""
Python bindings and single-window WindowSolver adapter for the zero-allocation C++ Gauss-Newton MHE kernel.
Loads the native _gn extension on demand, marshals WindowArrays into HartleyKernel and BloeschKernel instances, and
mirrors the stopping policies of inference.policies in C++.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np

from legged_estimation.inference.native.gn import load_gn
from legged_estimation.inference.policies import BloeschGN, Converged, Fixed, P3
from legged_estimation.inference.protocol import Solution
from legged_estimation.problems.arrays import WindowArrays
from legged_estimation.problems.elimination import UndeterminedNode

if TYPE_CHECKING:
    from legged_estimation.inference import _gn
    from legged_estimation.problems.bloesch.window import BloeschWindow
    from legged_estimation.problems.hartley.window import HartleyWindow

MAX_STEPS = 64  # cpp/include/legged/core/policy.hpp kMaxSteps, compared in tests/test_build.py: Outcome holds no more


def kernel_module() -> ModuleType:
    return load_gn()


def policy_fields(policy: Converged | P3 | BloeschGN | Fixed) -> dict:
    """
    Serializes a stopping policy dataclass into the flat dictionary expected by the C++ kernel.
    Args:
        - policy: stopping policy instance (Converged, P3, BloeschGN, or Fixed)
    Returns:
        - fields: dictionary containing "kind" and policy numeric parameters
    Raises:
        - ValueError: if policy type is unsupported or max_steps/k exceeds MAX_STEPS
    """
    kinds = {Converged: "converged", P3: "p3", BloeschGN: "bloesch", Fixed: "fixed"}
    if type(policy) not in kinds:
        raise ValueError(f"no stopping policy {policy!r} in the kernel")
    fields = asdict(policy)
    if fields.get("max_steps", fields.get("k")) > MAX_STEPS:
        raise ValueError(f"the kernel runs a policy of at most {MAX_STEPS} steps, got {policy!r}")
    return {"kind": kinds[type(policy)], **fields}


@dataclass(frozen=True)
class GnOptions:
    """Stopping policy configuration for GnWindowSolver."""

    policy: Converged | P3 | BloeschGN | Fixed


def hartley_kernel(window: HartleyWindow, policy: Converged | P3 | Fixed) -> _gn.HartleyKernel:
    """
    Allocates and populates a single-window C++ HartleyKernel from a HartleyWindow.
    Args:
        - window: HartleyWindow to load into C++
        - policy: stopping policy validated at kernel construction
    Returns:
        - kernel: populated C++ HartleyKernel ready for single-window solves
    """
    a = window.to_arrays()
    # with no reading in the window, the robot holds at least the contacts it names
    named = [leg for legs in (*a.legs, a.anchor_legs) for leg in legs]
    contacts = next((len(y) for y in a.y if y is not None), 1 + max(named, default=0))
    kernel = kernel_module().HartleyKernel(horizon=len(window.nodes), contacts=contacts, recentre_radius_m=np.inf,
                                           sigma2_a=(1.0, 1.0, 1.0), sigma2_w=1.0, sigma2_bw=1.0, sigma2_ba=1.0,
                                           sigma2_c=1.0, policy=policy_fields(policy))
    load_hartley(kernel, a)
    return kernel


def load_hartley(kernel: _gn.HartleyKernel, a: WindowArrays) -> None:
    """
    Copies packed Hartley WindowArrays nodes, transitions, kinematics, and arrival data into a C++ HartleyKernel.
    Args:
        - kernel: target C++ HartleyKernel
        - a: serialized WindowArrays of Hartley's model with kinematic_linearization == "current"
    Raises:
        - ValueError: if kinematic_linearization is not "current" or frozen step_prior contacts are present
    """
    if a.kinematic_linearization != "current" or any(a.frozen):
        raise ValueError("the kernel holds kinematic_linearization current only")
    kernel.set_window(len(a.states), np.zeros(3))
    for j, (z, legs) in enumerate(zip(a.states, a.legs, strict=True)):
        kernel.set_node(j, np.asarray(z, dtype=float), list(legs))
    for j, ((acc, w, dt), legs, W) in enumerate(zip(a.imu, a.transition_legs, a.W_transition, strict=True)):
        kernel.set_transition(j, np.asarray(acc, dtype=float), np.asarray(w, dtype=float), float(dt), list(legs),
                              np.asarray(W, dtype=float))
    for j, (y, measured, placed, W) in enumerate(zip(a.y, a.measured, a.placed, a.W_kinematic, strict=True)):
        if measured:
            kernel.set_kinematic(j, np.asarray(y, dtype=float), list(measured), np.asarray(W, dtype=float),
                                 list(placed or ()))
        else:
            kernel.set_kinematic(j, None, [], None, [])
    kernel.set_arrival(np.asarray(a.anchor, dtype=float), list(a.anchor_legs), np.asarray(a.W0, dtype=float),
                       [int(s) for s in a.S0], np.asarray(a.c0, dtype=float))


def bloesch_kernel(window: BloeschWindow, policy: Converged | P3 | BloeschGN | Fixed) -> _gn.BloeschKernel:
    """
    Allocates and populates a single-window C++ BloeschKernel from a BloeschWindow.
    Args:
        - window: BloeschWindow to load into C++
        - policy: stopping policy validated at kernel construction
    Returns:
        - kernel: populated C++ BloeschKernel ready for single-window solves
    """
    a = window.to_arrays()
    one = (1.0, 1.0, 1.0)
    kernel = kernel_module().BloeschKernel(horizon=len(window.nodes), contacts=len(a.legs[0]), sigma2_a=one,
                                           sigma2_w=1.0, sigma2_ba=1.0, sigma2_bw=1.0, stance=one, swing=one,
                                           policy=policy_fields(policy))
    load_bloesch(kernel, a)
    return kernel


def load_bloesch(kernel: _gn.BloeschKernel, a: WindowArrays) -> None:
    """
    Copies packed Bloesch WindowArrays nodes, transitions, kinematics, and arrival data into a C++ BloeschKernel.
    Args:
        - kernel: target C++ BloeschKernel
        - a: serialized WindowArrays of Bloesch's model
    """
    kernel.set_window(len(a.states))
    for j, z in enumerate(a.states):
        kernel.set_node(j, np.asarray(z, dtype=float))
    for j, ((acc, w, dt), W) in enumerate(zip(a.imu, a.W_transition, strict=True)):
        kernel.set_transition(j, np.asarray(acc, dtype=float), np.asarray(w, dtype=float), float(dt),
                              np.asarray(W, dtype=float))
    for j, (y, measured, W) in enumerate(zip(a.y, a.measured, a.W_kinematic, strict=True)):
        if measured:
            kernel.set_kinematic(j, np.asarray(y, dtype=float), list(measured), np.asarray(W, dtype=float))
        else:
            kernel.set_kinematic(j, None, [], None)
    kernel.set_arrival(np.asarray(a.anchor, dtype=float), np.asarray(a.W0, dtype=float), np.asarray(a.c0, dtype=float))


def hartley_arrays(kernel: _gn.HartleyKernel) -> WindowArrays:
    """
    Reads the current window state and factor arrays back out of a C++ HartleyKernel as WindowArrays.
    Args:
        - kernel: active C++ HartleyKernel
    Returns:
        - arrays: reconstructed Hartley WindowArrays with kinematic_linearization == "current"
    """
    from legged_estimation.problems.hartley.window import transition_whitener  # Bloesch's runs load none of it

    n = kernel.nodes()
    states, legs = zip(*(kernel.node(j) for j in range(n)), strict=True)
    anchor, anchor_legs, W0, S0, c0 = kernel.arrival()
    imu, transition_legs, W_transition = [], [], []
    for j in range(n - 1):
        a, w, dt, m, W, wf, columns = kernel.transition(j)
        imu.append((a, w, dt))
        transition_legs.append(tuple(legs[j][c] for c in columns))
        W_transition.append(transition_whitener(W, wf, m))
    y, measured, placed, W_kinematic = [], [], [], []
    for j in range(n):
        those, W, points, added = kernel.kinematic(j)
        y.append(points if those else None)
        measured.append(tuple(those) if those else None)
        placed.append(tuple(added) if those else None)
        W_kinematic.append(W if those else None)
    return WindowArrays(family="hartley", states=list(states), legs=[tuple(x) for x in legs], anchor=anchor,
                        anchor_legs=tuple(anchor_legs), W0=W0, S0=np.array(S0), c0=c0,
                        kinematic_linearization="current", imu=imu, transition_legs=transition_legs,
                        W_transition=W_transition, y=y, measured=measured, placed=placed, W_kinematic=W_kinematic,
                        frozen=[[] if those else None for those in measured])


def driver_program() -> Path:
    """Returns the filesystem path to the compiled C++ legged_driver executable."""
    return Path(kernel_module().__file__).with_name("legged_driver")


def allocation_counter() -> Path:
    """Returns the filesystem path to the LD_PRELOAD heap allocation counter library."""
    return Path(kernel_module().__file__).with_name("liblegged_malloc_count.so")


class GnWindowSolver:
    """Single-window WindowSolver backend delegating Bloesch and Hartley solves to the compiled C++ GN kernel."""

    def solve(self, problem: BloeschWindow | HartleyWindow, options: GnOptions) -> Solution:
        """
        Solves a single Bloesch or Hartley window from its current warm-start nodes using the C++ kernel.
        Args:
            - problem: warm-started BloeschWindow or HartleyWindow
            - options: stopping policy configuration
        Returns:
            - solution: Solution containing updated window nodes, status, iteration count, and step norms
        Raises:
            - UndeterminedNode: if the initial QR factorization fails in C++
        """
        kernel = hartley_kernel(problem, options.policy) if problem.family == "hartley" else bloesch_kernel(
            problem, options.policy)
        t0 = time.perf_counter()
        status, success, steps, norms, _ = kernel.solve(policy_fields(options.policy))
        if status == "undetermined":
            raise UndeterminedNode("the kernel's first factorization of this window failed")
        unpack = type(problem.nodes[0]).unpack
        if problem.family == "hartley":
            nodes = tuple(unpack(*kernel.node(j)) for j in range(kernel.nodes()))
        else:
            nodes = tuple(unpack(kernel.node(j), problem.nodes[0].m) for j in range(kernel.nodes()))
        return Solution(replace(problem, nodes=nodes), status, success, steps, tuple(norms), None, "final",
                        time.perf_counter() - t0)
