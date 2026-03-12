r"""
Gauss-Newton stopping policies (Converged, P3, BloeschGN, Fixed) and shared step-by-step execution engine iterate()
measuring Gauss-Newton decrements \eta = ||A \delta||_2 with policy-specific backtracking, cap verification, and
fallback.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from legged_estimation.problems.protocol import WindowProblem

# below the floor, a step that no longer shrinks tenfold is rounding: the kernel's kStallRatio
STALL_RATIO = 0.1


@dataclass(frozen=True)
class Converged:
    """Stopping policy terminating at step tolerance tol, stalled rounding floor, or max_steps with optional guard."""

    tol: float
    floor: float
    max_steps: int
    first_step_on_failure: bool
    settled: float  # a last step below this is close to the fixed point though not at the stop rule

    def __post_init__(self) -> None:
        if self.tol > self.floor:
            raise ValueError(f"tol {self.tol} above floor {self.floor}: the floor test would be dead")
        if self.max_steps < 1:
            raise ValueError(f"max_steps {self.max_steps}: a run takes at least one step")


@dataclass(frozen=True)
class P3:
    r"""Minimum-iteration stopping policy running at least min_steps and continuing while \eta > tau up to max_steps."""

    tau: float
    min_steps: int
    max_steps: int
    floor: float  # a step below this may grow: it is rounding, not a failure
    settled: float  # a third step at or below this answers for a second that grew: Converged's settled

    def __post_init__(self) -> None:
        if self.min_steps > self.max_steps:
            raise ValueError(f"min_steps {self.min_steps} above max_steps {self.max_steps}: every window would fail")
        if self.max_steps < 1:
            raise ValueError(f"max_steps {self.max_steps}: a run takes at least one step")
        if not self.settled > 0.0:
            raise ValueError(f"settled {self.settled}: no third step would answer for a second that grew")


@dataclass(frozen=True)
class BloeschGN:
    """Converged stopping policy augmented with Armijo backtracking along the prior step when contraction stalls."""

    tol: float
    floor: float
    max_steps: int
    backtrack_floor: float
    shrink: float
    armijo: float
    max_halvings: int

    def __post_init__(self) -> None:
        if self.tol > self.floor:
            raise ValueError(f"tol {self.tol} above floor {self.floor}: the floor test would be dead")
        if not 0.0 < self.shrink < 1.0 or not 0.0 < self.armijo < 1.0:
            raise ValueError(f"shrink {self.shrink} and armijo {self.armijo} must lie in (0, 1)")
        if self.max_steps < 1:
            raise ValueError(f"max_steps {self.max_steps}: a run takes at least one step")


@dataclass(frozen=True)
class Fixed:
    """Fixed-budget Gauss-Newton policy executing exactly k full steps."""

    k: int

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k {self.k}: a run takes at least one step")


@dataclass(frozen=True)
class Outcome:
    """Gauss-Newton loop result holding the final WindowProblem iterate, status string, success flag, and step norms."""

    problem: object  # the window at its last iterate
    status: str  # converged, one_step, fixed, max_iterations, invalid
    success: bool
    step_norms: tuple[float, ...]


_FAILURES = (np.linalg.LinAlgError, ValueError)


def _at_the_cap(problem: WindowProblem, factorized: WindowProblem, norms: list[float], factorize: Callable) -> Outcome:
    """Verifies terminal factorization at max_steps, falling back to the last factorized iterate on failure."""
    try:
        factorize(problem)
    except _FAILURES:
        return Outcome(factorized, "max_iterations", False, (*norms, np.inf))
    return Outcome(problem, "max_iterations", False, tuple(norms))


def _converged(problem: WindowProblem, policy: Converged, factorize: Callable) -> Outcome:
    start, factorized = problem, None
    norms: list[float] = []
    last = np.inf
    try:
        for _ in range(policy.max_steps):
            factors = factorize(problem)
            step = factors.step()
            factorized = problem
            problem = problem.retract(step)
            norm = factors.step_norm()
            norms.append(norm)
            if norm < policy.tol or (norm < policy.floor and norm > STALL_RATIO * last):
                return Outcome(problem, "converged", True, tuple(norms))
            last = norm
    except _FAILURES:
        if factorized is None:
            raise
        norms.append(np.inf)
        problem = factorized
    if policy.first_step_on_failure and policy.max_steps > 1 and not norms[-1] < policy.settled:
        if len(norms) == 2 and norms[-1] == np.inf:  # the state after one step is the one that failed
            return Outcome(start, "max_iterations", False, tuple(norms))
        factors = factorize(start)
        return Outcome(start.retract(factors.step()), "max_iterations", False, tuple(norms))
    if norms[-1] == np.inf:  # the iterate that failed was left above
        return Outcome(problem, "max_iterations", False, tuple(norms))
    return _at_the_cap(problem, factorized, norms, factorize)


def _p3(problem: WindowProblem, policy: P3, factorize: Callable) -> Outcome:
    start, factorized = problem, None
    norms: list[float] = []
    second_grew = False
    try:
        for it in range(policy.max_steps):
            factors = factorize(problem)
            step = factors.step()  # a pivot or a residual that is not finite raises here, in the triangular solve
            factorized = problem
            problem = problem.retract(step)
            norm = factors.step_norm()
            grew = it >= 1 and norm >= norms[-1] and norm >= policy.floor
            norms.append(norm)
            if (it >= 2 and grew) or (second_grew and norm > policy.settled):
                return Outcome(start, "invalid", False, tuple(norms))
            second_grew = it == 1 and grew
            if it + 1 >= policy.min_steps and norm <= policy.tau:
                return Outcome(problem, "converged", True, tuple(norms))
    except _FAILURES:
        if factorized is None:
            raise
        return Outcome(start, "invalid", False, tuple(norms))
    if second_grew:  # no third step to answer for it
        return Outcome(start, "invalid", False, tuple(norms))
    return _at_the_cap(problem, factorized, norms, factorize)


def _sweep(problem: WindowProblem, factorize: Callable) -> tuple[list[np.ndarray], float]:
    factors = factorize(problem)
    return factors.step(), factors.step_norm()


def _retreat(previous: WindowProblem, step: list[np.ndarray], last: float, policy: BloeschGN) -> WindowProblem | None:
    """
    Halves step from alpha = 1/2 until cost <= base - armijo * alpha * last^2, returning None if all halvings fail.
    Args:
        - previous: WindowProblem prior to the full step
        - step: list of per-node tangent increments, each of shape (d_j,)
        - last: whitened step norm of step
        - policy: BloeschGN backtracking parameters
    Returns:
        - candidate: backtracked WindowProblem satisfying Armijo decrease, or None
    """
    alpha, base = 1.0, previous.cost()
    for _ in range(policy.max_halvings):
        alpha *= 0.5
        try:
            candidate = previous.retract([alpha * d for d in step])
            cost = candidate.cost()
        except _FAILURES:
            continue
        if cost <= base - policy.armijo * alpha * last * last:
            return candidate
    return None


def _bloesch(problem: WindowProblem, policy: BloeschGN, factorize: Callable) -> Outcome:
    norms: list[float] = []
    last = np.inf
    previous, previous_step = None, None
    for _ in range(policy.max_steps):
        try:
            step, norm = _sweep(problem, factorize)
        except _FAILURES:
            if previous is None:
                raise
            step, norm = None, np.inf
        wanting = step is None or (norm >= policy.backtrack_floor and norm > policy.shrink * last)
        if previous is not None and wanting:
            try:
                accepted = _retreat(previous, previous_step, last, policy)
                problem = problem if accepted is None else accepted
                step, norm = _sweep(problem, factorize)
            except _FAILURES:
                return Outcome(previous, "max_iterations", False, (*norms, np.inf))
        previous, previous_step = problem, step
        problem = problem.retract(step)
        norms.append(norm)
        if norm < policy.tol or (norm < policy.floor and norm > STALL_RATIO * last):
            return Outcome(problem, "converged", True, tuple(norms))
        last = norm
    return _at_the_cap(problem, previous, norms, factorize)


def _fixed(problem: WindowProblem, policy: Fixed, factorize: Callable) -> Outcome:
    norms = []
    for _ in range(policy.k):
        factors = factorize(problem)
        problem = problem.retract(factors.step())
        norms.append(factors.step_norm())
    return Outcome(problem, "one_step" if policy.k == 1 else "fixed", True, tuple(norms))


def iterate(problem: WindowProblem, policy: Converged | P3 | BloeschGN | Fixed, factorize: Callable) -> Outcome:
    """
    Executes Gauss-Newton iterations on problem from its current warm start according to policy.
    Args:
        - problem: warm-started WindowProblem
        - policy: stopping and fallback policy (Converged, P3, BloeschGN, or Fixed)
        - factorize: callable linearizing and factorizing a WindowProblem into an object with step() and step_norm()
    Returns:
        - outcome: Outcome holding the terminal WindowProblem, status, success flag, and per-step norms
    """
    if isinstance(policy, Converged):
        return _converged(problem, policy, factorize)
    if isinstance(policy, P3):
        return _p3(problem, policy, factorize)
    if isinstance(policy, BloeschGN):
        if not problem.has_cost:
            raise ValueError(f"{problem.family}'s window has no cost: it cannot backtrack")
        return _bloesch(problem, policy, factorize)
    if isinstance(policy, Fixed):
        return _fixed(problem, policy, factorize)
    raise ValueError(f"unknown policy {policy!r}")
