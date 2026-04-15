"""
Column-sharded forward-mode Jacobian evaluation across spawned worker processes for CPU calibration.
Distributes tangent direction subsets across isolated XLA processes for single-run filters, multi-run pools, and
implicit-tangent moving-horizon estimators, assembling residual r and full Jacobian J in the parent process.
"""

from __future__ import annotations

import functools
import multiprocessing
import os
import time
import traceback
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legged_estimation.differentiable import bloesch_ekf as jbekf
from legged_estimation.differentiable import bloesch_model as bm
from legged_estimation.differentiable import hartley_inekf as jinekf
from legged_estimation.differentiable import hartley_model as hm
from legged_estimation.differentiable import loss as jl
from legged_estimation.differentiable import takes
from legged_estimation.differentiable.steps import Steps


class HartleyRun(NamedTuple):
    """Picklable NumPy-backed trajectory bundle for evaluating Hartley InEKF calibration residuals."""

    steps: Steps  # the run's steps
    x0: hm.State  # the prior mean, every slot outside the state
    P0: np.ndarray  # its covariance, (15, 15)
    radius: float  # the recentring radius, m
    truth: jl.Truth  # the truth of the run's rows
    rows: jl.Rows  # the rows the loss reads
    dt: float  # the sample period, s
    sigma_v: float  # the truth's velocity standard deviation, m/s
    sigma_t: float  # the truth's attitude standard deviation, rad


class BloeschRun(NamedTuple):
    """Picklable NumPy-backed trajectory bundle for evaluating Bloesch EKF calibration residuals."""

    steps: Steps  # the run's steps
    x0: bm.State  # the prior mean
    P0: np.ndarray  # its covariance, (15 + 3m, 15 + 3m)
    truth: jl.Truth  # the truth of the run's rows
    rows: jl.Rows  # the rows the loss reads
    dt: float  # the sample period, s
    sigma_v: float  # the truth's velocity standard deviation, m/s
    sigma_t: float  # the truth's attitude standard deviation, rad


class MheRun(NamedTuple):
    """Picklable NumPy-backed trajectory bundle for evaluating Bloesch or Hartley MHE calibration residuals."""

    family: str  # hartley or bloesch
    steps: Steps  # the run's steps
    x0: object  # the prior mean: hm.State with every slot outside the state, or bm.State
    P0: np.ndarray  # its covariance (Hartley's on the base and the biases, world frame)
    horizon: int  # N, the intervals a window spans
    policy: object  # the windows' stopping policy (inference/policies.py Converged or BloeschGN)
    radius: float  # Hartley's working frame's radius, m
    truth: jl.Truth  # the truth of the run's rows
    rows: jl.Rows  # the rows the loss reads
    dt: float  # the sample period, s
    sigma_v: float  # the truth's velocity standard deviation, m/s
    sigma_t: float  # the truth's attitude standard deviation, rad


class PoolRun(NamedTuple):
    """Picklable NumPy-backed multi-run pool bundle for batched filter residual evaluation."""

    family: str  # hartley or bloesch
    pool: takes.Pool  # the runs padded to one length and stacked, with their priors
    radius: float | None  # Hartley's recentring radius, m
    truths: tuple[jl.Truth, ...]  # each run's truth of its steps
    rows: tuple[jl.Rows, ...]  # the rows each run's loss reads
    dt: float  # the sample period, s
    sigma_v: float  # the truth's velocity standard deviation, m/s
    sigma_t: float  # the truth's attitude standard deviation, rad
    weights: tuple[float, ...] | None = None  # each run's weight of its residuals


def numpy_tree(tree: object) -> object:
    return jax.tree_util.tree_map(np.asarray, tree)


def hartley_residual(run: HartleyRun, par: jl.Parameterization) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """
    Builds a JAX-traceable callable mapping reduced coordinates phi to Hartley InEKF loss residuals.
    Args:
        - run: picklable Hartley InEKF run inputs and ground truth
        - par: affine log-variance parameterization
    Returns:
        - residual_fn: traceable callable mapping phi of shape (q,) to r of shape (m,)
    """
    steps, x0, truth = (jax.tree_util.tree_map(jnp.asarray, t) for t in (run.steps, run.x0, run.truth))
    P0 = jnp.asarray(run.P0)

    def residual(phi: jnp.ndarray) -> jnp.ndarray:
        out = jinekf.run(par.theta(phi), steps, x0, P0, run.radius, 0.0, True)
        return jl.residuals(out.x.v, out.x.R, truth, run.rows, run.dt, run.sigma_v, run.sigma_t)

    return residual


def bloesch_residual(run: BloeschRun, par: jl.Parameterization) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """
    Builds a JAX-traceable callable mapping reduced coordinates phi to Bloesch EKF loss residuals.
    Args:
        - run: picklable Bloesch EKF run inputs and ground truth
        - par: affine log-variance parameterization
    Returns:
        - residual_fn: traceable callable mapping phi of shape (q,) to r of shape (m,)
    """
    steps, x0, truth = (jax.tree_util.tree_map(jnp.asarray, t) for t in (run.steps, run.x0, run.truth))
    P0 = jnp.asarray(run.P0)

    def residual(phi: jnp.ndarray) -> jnp.ndarray:
        out = jbekf.run(par.theta(phi), steps, x0, P0, 0.0)
        return jl.residuals(out.x.v, out.x.R, truth, run.rows, run.dt, run.sigma_v, run.sigma_t)

    return residual


def pool_residual(run: PoolRun, par: jl.Parameterization) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """
    Builds a JAX-traceable callable mapping reduced coordinates phi to stacked multi-run residuals.
    Args:
        - run: picklable multi-run pool inputs and per-run ground truths
        - par: affine log-variance parameterization
    Returns:
        - residual_fn: traceable callable mapping phi of shape (q,) to r of shape (m,)
    """
    steps, x0 = (jax.tree_util.tree_map(jnp.asarray, t) for t in (run.pool.steps, run.pool.x0))
    pool = takes.Pool(steps, x0, jnp.asarray(run.pool.P0), tuple(int(n) for n in run.pool.lengths))
    truths = tuple(jax.tree_util.tree_map(jnp.asarray, t) for t in run.truths)

    def residual(phi: jnp.ndarray) -> jnp.ndarray:
        v, R = takes.run(run.family, par.theta(phi), pool, run.radius)
        return takes.residuals(v, R, truths, run.rows, pool.lengths, run.dt, run.sigma_v, run.sigma_t, run.weights)

    return residual


@functools.partial(jax.jit, static_argnums=(4, 5, 6))
def _mhe_residual(v: jnp.ndarray, R: jnp.ndarray, truth: jl.Truth, rows: jl.Rows,
                  dt: float, sigma_v: float, sigma_t: float) -> jnp.ndarray:
    return jl.residuals(v, R, truth, rows, dt, sigma_v, sigma_t)


@functools.partial(jax.jit, static_argnums=(6, 7, 8))
def _mhe_along(v: jnp.ndarray, R: jnp.ndarray, dv: jnp.ndarray, dR: jnp.ndarray, truth: jl.Truth,
               rows: jl.Rows, dt: float, sigma_v: float, sigma_t: float) -> jnp.ndarray:
    def residual(vv: jnp.ndarray, RR: jnp.ndarray) -> jnp.ndarray:
        return jl.residuals(vv, RR, truth, rows, dt, sigma_v, sigma_t)

    return jax.vmap(lambda a, b: jax.jvp(residual, (v, R), (a, b))[1])(dv, dR)  # (k, m)


def mhe_columns(run: MheRun, theta: np.ndarray, directions: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray | None, int]:
    """
    Evaluates MHE loss residuals, optional implicit-route directional derivatives, and unsettled window count.
    Args:
        - run: picklable MHE run configuration and ground truth
        - theta: full log-variance vector, shape (P,)
        - directions: optional log-variance tangent rows, shape (k, P)
    Returns:
        - r: normalized residual vector, shape (m,)
        - T: directional residual derivatives, shape (k, m), or None when directions is None
        - unsettled: count of windows whose next Gauss-Newton step exceeded policy.floor
    """
    from legged_estimation.differentiable import mhe

    truth = jax.tree_util.tree_map(jnp.asarray, run.truth)
    rows = jax.tree_util.tree_map(jnp.asarray, run.rows)
    tangents = None if directions is None else np.hstack([directions, np.zeros((len(directions), 1))])  # (k, P + 1)
    out = mhe.run(run.family, np.asarray(theta, dtype=float), run.steps, run.x0, run.P0, run.horizon, run.policy,
                  route="implicit", radius=run.radius, directions=tangents)
    v, R = jnp.asarray(out.x.v), jnp.asarray(out.x.R)
    r = _mhe_residual(v, R, truth, rows, run.dt, run.sigma_v, run.sigma_t)
    floor = getattr(run.policy, "floor", np.inf)
    unsettled = int(np.sum(~np.isfinite(out.residual_step) | (out.residual_step > floor)))
    if directions is None:
        return np.asarray(r), None, unsettled
    T = _mhe_along(v, R, jnp.moveaxis(out.dx.v, 1, 0), jnp.moveaxis(out.dx.R, 1, 0), truth, rows, run.dt,
                   run.sigma_v, run.sigma_t)
    return np.asarray(r), np.asarray(T), unsettled


def columns(f: Callable[[jnp.ndarray], jnp.ndarray], directions: jnp.ndarray) -> Callable:
    """
    Wraps f: R^q -> R^m into a callable evaluating (f(phi), JVP rows along directions) in one shared primal pass.
    Args:
        - f: traceable residual function mapping phi of shape (q,) to r of shape (m,)
        - directions: tangent direction rows, shape (k, q)
    Returns:
        - at: callable mapping phi of shape (q,) to (r of shape (m,), tangents of shape (k, m))
    """
    def at(phi: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        return jax.vmap(lambda v: jax.jvp(f, (phi,), (v,)), out_axes=(None, 0))(directions)

    return at


def _serve(build: Callable, args: tuple, directions: np.ndarray, core: int | None, primal: bool,
           conn: object) -> None:
    """
    Worker loop compiling JVP columns on a pinned CPU core and serving ("columns", (r, T)) over pipe conn.
    Args:
        - build: picklable residual factory callable
        - args: positional arguments passed to build
        - directions: assigned tangent direction rows, shape (k, q)
        - core: optional CPU core index for sched_setaffinity
        - primal: whether this worker returns primal residual r alongside T
        - conn: multiprocessing Pipe connection endpoint
    """
    try:
        if core is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {core})
        t0 = time.perf_counter()
        V = jnp.asarray(directions)
        step = jax.jit(columns(build(*args), V)).lower(jnp.zeros(V.shape[1])).compile()
        conn.send(("ready", time.perf_counter() - t0))
        while True:
            phi = conn.recv()
            if phi is None:
                break
            r, T = step(jnp.asarray(phi))
            conn.send(("columns", (np.asarray(r) if primal else None, np.asarray(T))))
    except Exception:  # noqa: BLE001 (the caller raises it)
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


def _serve_mhe(run: MheRun, directions: np.ndarray, core: int | None, primal: bool, conn: object) -> None:
    """
    Worker loop serving MHE residuals, directional derivatives, and unsettled counts over pipe conn.
    Args:
        - run: picklable MheRun bundle
        - directions: assigned log-variance tangent rows, shape (k, P)
        - core: optional CPU core index for sched_setaffinity
        - primal: whether this worker returns primal residual r alongside T
        - conn: multiprocessing Pipe connection endpoint
    """
    try:
        if core is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, {core})
        conn.send(("ready", 0.0))
        while True:
            theta = conn.recv()
            if theta is None:
                break
            r, T, unsettled = mhe_columns(run, theta, directions)
            conn.send(("columns", (r if primal else None, T, unsettled)))
    except Exception:  # noqa: BLE001 (the caller raises it)
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


class JacobianPool:
    """Multiprocess worker pool evaluating residual r and forward-mode Jacobian J split by columns across CPU cores."""

    def __init__(self, build: Callable, args: tuple, q: int, workers: int, cores: list[int] | None = None):
        """
        Spawns up to min(workers, q) processes and starts asynchronous XLA compilation of assigned Jacobian columns.
        Args:
            - build: picklable factory build(*args) -> traceable callable (phi -> r)
            - args: picklable arguments for build
            - q: dimension of coordinate vector phi
            - workers: requested worker process count (clamped to [1, q])
            - cores: optional list of CPU core indices to pin workers round-robin
        """
        if cores is None:
            cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [None]
        eye = np.eye(q)
        self._spawn(_serve, lambda cols: (build, args, eye[cols]), q, workers, cores)

    def _spawn(self, target: Callable, args_of: Callable, q: int, workers: int, cores: list) -> None:
        workers = max(1, min(int(workers), q))
        context = multiprocessing.get_context("spawn")
        self.q = q
        self.split = np.array_split(np.arange(q), workers)
        self.compile_seconds: list[float] | None = None
        self._conns, self._procs = [], []
        for i, cols in enumerate(self.split):
            mine, theirs = context.Pipe()
            p = context.Process(target=target, args=(*args_of(cols), cores[i % len(cores)], i == 0, theirs),
                                daemon=True)
            p.start()
            theirs.close()
            self._conns.append(mine)
            self._procs.append(p)

    def _receive(self, conn: object, tag: str) -> object:
        proc = self._procs[self._conns.index(conn)]
        while not conn.poll(1.0):
            if not proc.is_alive():
                raise RuntimeError(f"a Jacobian worker died, exit code {proc.exitcode} (-9: killed, the kernel's "
                                   "out-of-memory killer among others)")
        try:
            kind, payload = conn.recv()
        except EOFError as closed:
            proc.join(timeout=5)
            raise RuntimeError(f"a Jacobian worker died, exit code {proc.exitcode}") from closed
        if kind == "error":
            raise RuntimeError(f"a Jacobian worker failed:\n{payload}")
        if kind != tag:
            raise RuntimeError(f"a Jacobian worker answered {kind!r}, not {tag!r}")
        return payload

    def ready(self) -> list[float]:
        """
        Blocks until all spawned workers complete XLA compilation.
        Returns:
            - compile_seconds: per-worker compilation wall-clock times in s
        """
        if self.compile_seconds is None:
            self.compile_seconds = [float(self._receive(c, "ready")) for c in self._conns]
        return self.compile_seconds

    def __call__(self, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Args:
            - phi: reduced coordinate vector, shape (q,)
        Returns:
            - r: residual vector, shape (m,)
            - J: assembled Jacobian matrix, shape (m, q)
        """
        self.ready()
        phi = np.asarray(phi, dtype=float)
        for c in self._conns:
            c.send(phi)
        parts = [self._receive(c, "columns") for c in self._conns]
        r = parts[0][0]
        J = np.empty((len(r), self.q))
        for cols, (_, T) in zip(self.split, parts, strict=True):
            J[:, cols] = T.T
        return r, J

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(None)
            except (BrokenPipeError, OSError):
                pass
        for p in self._procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
        for c in self._conns:
            c.close()
        self._conns, self._procs = [], []

    def __enter__(self) -> JacobianPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class MhePool(JacobianPool):
    """Unpinned multiprocess worker pool evaluating MHE residuals and directional implicit-route Jacobian columns."""

    def __init__(self, run: MheRun, directions: np.ndarray, workers: int):
        """
        Spawns up to min(workers, q) unpinned worker processes for directional MHE sensitivity evaluation.
        Args:
            - run: picklable MheRun trajectory bundle
            - directions: log-variance tangent rows, shape (q, P)
            - workers: requested worker process count (clamped to [1, q])
        """
        directions = np.asarray(directions, dtype=float)
        self._spawn(_serve_mhe, lambda cols: (run, directions[cols]), len(directions), workers, [None])
        self.unsettled: int | None = None

    def __call__(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Args:
            - theta: full log-variance vector, shape (P,)
        Returns:
            - r: residual vector, shape (m,)
            - J: directional Jacobian matrix along self.directions, shape (m, q)
        """
        self.ready()
        theta = np.asarray(theta, dtype=float)
        for c in self._conns:
            c.send(theta)
        parts = [self._receive(c, "columns") for c in self._conns]
        r = parts[0][0]
        J = np.empty((len(r), self.q))
        for cols, (_, T, _) in zip(self.split, parts, strict=True):
            J[:, cols] = T.T
        self.unsettled = parts[0][2]
        return r, J

    def __enter__(self) -> MhePool:
        return self
