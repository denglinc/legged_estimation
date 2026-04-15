r"""
Differentiable Markov-chain QR elimination, fixed-shape Gauss-Newton solvers, and implicit differentiation in JAX.
Supports forward-mode unrolled tangents through solver loops and implicit sensitivity solves K \dot\delta^* = b on
stationarity condition F = A^\top e = 0 (with K = dF/d\delta and b = -(dF/dw) \dot w) via Jacobi-equilibrated LU with
iterative refinement or \Lambda-preconditioned Richardson sweeps.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl

PIVOT_TOLERANCE = 1e-10
STALL_RATIO = 0.1
CONVERGED, FIXED, CAP, FAILED = 0, 1, 2, 3


class Factors(NamedTuple):
    """Upper-bidiagonal block QR factorization R_diag, R_next, whitened RHS d = Q^T e, and pivot health flag."""

    R_diag: jnp.ndarray  # (L, d, d)
    R_next: jnp.ndarray  # (L - 1, d, d)
    d: jnp.ndarray  # (L, d)
    ok: jnp.ndarray  # bool


def chain_qr(blocks: list[tuple]) -> Factors:
    """
    Factorizes a block-bidiagonal chain of L nodes via sequential reduced QR on Jacobian columns only.
    Note: Appends temporary ghost unit rows for untouched next-node columns to prevent zero QR pivots under autodiff.
    Args:
        - blocks: L tuples (A_own shape (r, d), A_next shape (r, d) or None, e shape (r,), optional untouched (d,))
    Returns:
        - factors: Factors with R_diag shape (L, d, d), R_next shape (L - 1, d, d), d shape (L, d), ok shape ()
    """
    d = blocks[0][0].shape[1]
    carry_R, carry_d = jnp.zeros((0, d)), jnp.zeros(0)
    R_diag, R_next, rhs, ok = [], [], [], jnp.asarray(True)
    for j, block in enumerate(blocks):
        A_own, A_next, e = block[:3]
        untouched = block[3] if len(block) > 3 else None
        last = A_next is None
        if last:
            M = jnp.concatenate([carry_R, A_own])
            t = jnp.concatenate([carry_d, e])
        else:
            M = jnp.concatenate([jnp.concatenate([carry_R, jnp.zeros_like(carry_R)], axis=1),
                                 jnp.concatenate([A_own, A_next], axis=1)])
            t = jnp.concatenate([carry_d, e])
            if untouched is not None:
                ghost = jnp.diag(jnp.where(untouched, 1.0, 0.0))
                M = jnp.concatenate([M, jnp.concatenate([jnp.zeros((d, d)), ghost], axis=1)])
                t = jnp.concatenate([t, jnp.zeros(d)])
        Q, R = jnp.linalg.qr(M, mode="reduced")
        qt = Q.T @ t
        pivots = jnp.abs(jnp.diag(R[:d, :d]))
        ok = ok & (jnp.min(pivots) > PIVOT_TOLERANCE * jnp.max(pivots))
        R_diag.append(R[:d, :d])
        rhs.append(qt[:d])
        if not last:
            R_next.append(R[:d, d:])
            carry_R, carry_d = R[d:2 * d, d:], qt[d:2 * d]
            if untouched is not None:
                keep = ~untouched
                carry_R = jnp.where(keep[:, None] & keep[None, :], carry_R, 0.0)
                carry_d = jnp.where(keep, carry_d, 0.0)
    return Factors(jnp.stack(R_diag), jnp.stack(R_next) if R_next else jnp.zeros((0, d, d)), jnp.stack(rhs), ok)


def back_substitute(f: Factors) -> jnp.ndarray:
    r"""
    Solves the upper-bidiagonal QR system R \delta = -d by backward substitution from node L - 1 to 0.
    Args:
        - f: chain QR factorization across L nodes of tangent dimension d
    Returns:
        - delta: stacked Gauss-Newton node increments, shape (L, d)
    """
    L = f.R_diag.shape[0]
    out = [None] * L
    for j in range(L - 1, -1, -1):
        b = f.d[j] if j == L - 1 else f.d[j] + f.R_next[j] @ out[j + 1]
        out[j] = -jsl.solve_triangular(f.R_diag[j], b, lower=False)
    return jnp.stack(out)  # (L, d)


def solve_normal(f: Factors, g: jnp.ndarray) -> jnp.ndarray:
    r"""
    Solves \Lambda x = g with \Lambda = R^\top R via forward R^\top substitution and backward R substitution.
    Args:
        - f: chain QR factorization across L nodes of tangent dimension d
        - g: right-hand side stacked per node, shape (L, d)
    Returns:
        - x: solution \Lambda^{-1} g stacked per node, shape (L, d)
    """
    L = f.R_diag.shape[0]
    z = [None] * L
    for j in range(L):
        b = g[j] if j == 0 else g[j] - f.R_next[j - 1].T @ z[j - 1]
        z[j] = jsl.solve_triangular(f.R_diag[j], b, lower=False, trans="T")
    out = [None] * L
    for j in range(L - 1, -1, -1):
        b = z[j] if j == L - 1 else z[j] - f.R_next[j] @ out[j + 1]
        out[j] = jsl.solve_triangular(f.R_diag[j], b, lower=False)
    return jnp.stack(out)  # (L, d)


def step_norm(f: Factors) -> jnp.ndarray:
    r"""
    Evaluates the whitened Gauss-Newton step norm ||A \delta||_2 = ||d||_2.
    Args:
        - f: chain QR factorization
    Returns:
        - norm: Euclidean norm of f.d, shape ()
    """
    return jnp.sqrt(jnp.sum(f.d * f.d))


def newest_covariance(f: Factors) -> jnp.ndarray:
    r"""
    Evaluates the terminal marginal covariance (R_{L-1,L-1}^\top R_{L-1,L-1})^{-1}.
    Args:
        - f: chain QR factorization across L nodes of tangent dimension d
    Returns:
        - P_newest: symmetrized marginal covariance of the newest node, shape (d, d)
    """
    Ri = jsl.solve_triangular(f.R_diag[-1], jnp.eye(f.R_diag.shape[1]), lower=False)
    P = Ri @ Ri.T
    return 0.5 * (P + P.T)


class Policy(NamedTuple):
    """Static Gauss-Newton stopping policy mirroring Converged, BloeschGN, or Fixed."""

    kind: str  # converged, bloesch or fixed
    tol: float = 1e-10
    floor: float = 1e-6
    max_steps: int = 20
    backtrack_floor: float = 1e-3
    shrink: float = 0.5
    armijo: float = 1e-4
    max_halvings: int = 30


def policy_of(p: object) -> Policy:
    """
    Converts an inference.policies dataclass (Converged, BloeschGN, or Fixed) into a static JAX Policy.
    Args:
        - p: policy configuration instance from inference.policies
    Returns:
        - policy: static Policy NamedTuple
    """
    name = type(p).__name__
    if name == "Converged":
        return Policy("converged", p.tol, p.floor, p.max_steps)
    if name == "BloeschGN":
        return Policy("bloesch", p.tol, p.floor, p.max_steps, p.backtrack_floor, p.shrink, p.armijo, p.max_halvings)
    if name == "Fixed":
        return Policy("fixed", max_steps=p.k)
    raise ValueError(f"policy {p!r} is not mirrored here")


class Family(NamedTuple):
    """Model-specific linearization, retraction, cost, and free-variable callbacks for generic window solving."""

    linearize: Callable  # window -> blocks of chain_qr
    retract: Callable  # (window, increments (L, d)) -> window
    cost: Callable  # window -> 1/2 |e|^2
    free: Callable | None = None  # window -> the coordinates that are variables, bool (L, d); None: all of them


class Result(NamedTuple):
    """Window Gauss-Newton solve outcome holding the solved window, integer status code, step count, and final norm."""

    window: object
    status: jnp.ndarray  # CONVERGED, FIXED, CAP or FAILED
    steps: jnp.ndarray  # the steps taken
    last_norm: jnp.ndarray  # the last step's norm


def _sweep(fam: Family, w: object) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    f = chain_qr(fam.linearize(w))
    step = back_substitute(f)
    norm = step_norm(f)
    ok = f.ok & jnp.all(jnp.isfinite(step))
    return step, jnp.where(ok, norm, jnp.inf), ok


def _select(c: jnp.ndarray, a: object, b: object) -> object:
    return jax.tree_util.tree_map(lambda u, v: jnp.where(c, u, v), a, b)


def _retreat(fam: Family, previous: object, step: jnp.ndarray, last: jnp.ndarray,
             p: Policy) -> tuple[object, jnp.ndarray]:
    """
    Halves a previous full Gauss-Newton step until the Armijo decrease condition is satisfied.
    Args:
        - fam: model window callbacks
        - previous: window state prior to the full step
        - step: previous full Gauss-Newton increment, shape (L, d)
        - last: previous step norm ||A step||_2, shape ()
        - p: stopping policy with Armijo and max_halvings settings
    Returns:
        - candidate: backtracked window iterate
        - found: boolean flag indicating Armijo condition was satisfied, shape ()
    """
    base = fam.cost(previous)

    def cond(s: tuple) -> jnp.ndarray:
        i, _, found, _ = s
        return (i < p.max_halvings) & ~found

    def body(s: tuple) -> tuple:
        i, alpha, _, _ = s
        alpha = 0.5 * alpha
        candidate = fam.retract(previous, alpha * step)
        found = fam.cost(candidate) <= base - p.armijo * alpha * last * last
        return i + 1, alpha, found, candidate

    _, _, found, candidate = jax.lax.while_loop(cond, body, (0, jnp.asarray(1.0), jnp.asarray(False), previous))
    return candidate, found


def solve(fam: Family, w0: object, p: Policy) -> Result:
    """
    Solves a window from its warm start via Gauss-Newton iterations under policy p.
    Args:
        - fam: model window callbacks
        - w0: warm-started window pytree
        - p: static Gauss-Newton stopping policy
    Returns:
        - result: Result containing solved window, status code, iteration count, and final step norm
    """
    if p.kind == "fixed":
        def fixed(_: int, s: tuple) -> tuple:
            w, ok, norm = s
            step, n, good = _sweep(fam, w)
            retracted = fam.retract(w, jnp.where(good, step, 0.0))
            return _select(good, retracted, w), ok & good, n
        w, ok, norm = jax.lax.fori_loop(0, p.max_steps, fixed, (w0, jnp.asarray(True), jnp.asarray(0.0)))
        return Result(w, jnp.where(ok, FIXED, FAILED), jnp.asarray(p.max_steps), norm)

    bloesch = p.kind == "bloesch"
    blocks = fam.linearize(w0)
    zero_step = jnp.zeros((len(blocks), blocks[0][0].shape[1]))

    def cond(s: tuple) -> jnp.ndarray:
        return ~s[3]

    def body(s: tuple) -> tuple:
        w, last, it, _, status, previous, previous_step, has_previous = s
        step, norm, ok = _sweep(fam, w)
        fallback = w
        if bloesch:
            wanting = ~ok | ((norm >= p.backtrack_floor) & (norm > p.shrink * last))
            go_back = has_previous & wanting

            def back(_: None) -> tuple:
                candidate, found = _retreat(fam, previous, previous_step, last, p)
                again = _select(found, candidate, w)
                s2, n2, ok2 = _sweep(fam, again)
                return again, s2, n2, ok2, previous

            w, step, norm, ok, fallback = jax.lax.cond(go_back, back, lambda _: (w, step, norm, ok, w), None)
        new = fam.retract(w, jnp.where(ok, step, 0.0))
        it = it + 1
        converged = ok & ((norm < p.tol) | ((norm < p.floor) & (norm > STALL_RATIO * last)))
        failed = ~ok
        cap = it >= p.max_steps
        done = converged | failed | cap
        status = jnp.where(converged, CONVERGED, jnp.where(failed, FAILED, CAP))
        out = _select(failed, fallback, new)
        return out, norm, it, done, status, w, step, jnp.asarray(True)

    start = (w0, jnp.asarray(jnp.inf), jnp.asarray(0), jnp.asarray(False), jnp.asarray(CAP), w0, zero_step,
             jnp.asarray(False))
    w, last, it, _, status, _, _, _ = jax.lax.while_loop(cond, body, start)
    return Result(w, status, it, last)


def gradient(fam: Family, w: object) -> jnp.ndarray:
    r"""
    Evaluates the normal-equation stationarity residual F(w) = A^\top e stacked per node.
    Args:
        - fam: model window callbacks
        - w: window pytree of L nodes with tangent dimension d
    Returns:
        - g: per-node stationarity gradient A^\top e, shape (L, d)
    """
    blocks = fam.linearize(w)
    L, d = len(blocks), blocks[0][0].shape[1]
    g = jnp.zeros((L, d))
    for j, (A_own, A_next, e, *_) in enumerate(blocks):
        g = g.at[j].add(A_own.T @ e)
        if A_next is not None:
            g = g.at[j + 1].add(A_next.T @ e)
    return g


def implicit_jacobian(fam: Family, w: object) -> jnp.ndarray:
    r"""
    Evaluates the dense stationarity matrix K = dF/d\delta at \delta = 0 via forward-mode autodiff.
    Args:
        - fam: model window callbacks
        - w: window pytree of L nodes with tangent dimension d
    Returns:
        - K: dense stationarity matrix, shape (L * d, L * d)
    """
    L, d = len(fam.linearize(w)), fam.linearize(w)[0][0].shape[1]

    def F(delta: jnp.ndarray) -> jnp.ndarray:
        return gradient(fam, fam.retract(w, delta.reshape(L, d))).reshape(-1)

    return jax.jacfwd(F)(jnp.zeros(L * d))  # (L * d, L * d)


def implicit_tangent(fam: Family, w_star: object, dw: object, method: str = "direct",
                     iterations: int = 5) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""
    Solves the implicit sensitivity system K \dot\delta^* = -(dF/dw) \dot w at a stationary window w_star.
    Args:
        - fam: model window callbacks
        - w_star: solved stationary window pytree of L nodes with tangent dimension d
        - dw: input window tangent pytree (node tangents are zeroed internally)
        - method: linear solver ("direct" Jacobi-equilibrated LU with refinement or "iterative" \Lambda-preconditioned)
        - iterations: number of preconditioned Richardson sweeps when method == "iterative"
    Returns:
        - delta_dot: fixed-point state tangent increments \dot\delta^*, shape (L, d)
        - residual: relative linear-system residual ||K \dot\delta^* + (dF/dw) \dot w||_2 / ||(dF/dw) \dot w||_2,
          shape ()
    """
    blocks = fam.linearize(w_star)
    L, d = len(blocks), blocks[0][0].shape[1]
    dw = dw._replace(nodes=jax.tree_util.tree_map(jnp.zeros_like, dw.nodes))
    rhs = jax.jvp(lambda win: gradient(fam, win), (w_star,), (dw,))[1].reshape(-1)  # (L * d,)

    def J_times(T: jnp.ndarray) -> jnp.ndarray:
        return jax.jvp(lambda delta: gradient(fam, fam.retract(w_star, delta.reshape(L, d))).reshape(-1),
                       (jnp.zeros(L * d),), (T,))[1]

    if method == "direct":
        J = implicit_jacobian(fam, w_star)
        if fam.free is not None:  # a placeholder's residual is zero at every point: its rows of J are the identity's
            free = fam.free(w_star).reshape(-1)
            J = jnp.where(free[:, None] & free[None, :], J, 0.0) + jnp.diag(jnp.where(free, 0.0, 1.0))
            rhs = jnp.where(free, rhs, 0.0)
        # Jacobi's scaling, and one step of refinement with the residual from F's own derivative: J's condition is
        # about the square of the sweep's, and the solve alone loses that many digits
        diag = jnp.abs(jnp.diag(J))
        s = 1.0 / jnp.sqrt(jnp.where(diag > 0.0, diag, 1.0))
        lu = jsl.lu_factor(s[:, None] * J * s[None, :])
        T = -s * jsl.lu_solve(lu, s * rhs)
        r = J_times(T) + rhs
        if fam.free is not None:
            r = jnp.where(free, r, 0.0)
        T = T - s * jsl.lu_solve(lu, s * r)
    elif method == "iterative":
        f = chain_qr(blocks)
        T = jax.lax.fori_loop(0, iterations,
                              lambda _, T: T - solve_normal(f, (J_times(T) + rhs).reshape(L, d)).reshape(-1),
                              jnp.zeros(L * d))
    else:
        raise ValueError(f"unknown method {method!r}")
    residual = jnp.linalg.norm(J_times(T) + rhs) / jnp.maximum(jnp.linalg.norm(rhs), 1e-300)
    return T.reshape(L, d), residual


def implicit_solve(fam: Family, p: Policy, method: str = "direct", iterations: int = 5) -> Callable:
    """
    Builds a custom-JVP window solver differentiating the fixed point implicitly via implicit_tangent.
    Args:
        - fam: model window callbacks
        - p: static Gauss-Newton stopping policy for primal solves
        - method: implicit tangent linear solver ("direct" or "iterative")
        - iterations: preconditioned sweep count when method == "iterative"
    Returns:
        - solved: custom-JVP function mapping warm-started window w to stationary window w_star
    """

    @jax.custom_jvp
    def solved(w: object) -> object:
        return solve(fam, w, p).window

    @solved.defjvp
    def solved_jvp(primals: tuple, tangents: tuple) -> tuple:
        (w,), (dw,) = primals, tangents
        w_star = solved(w)
        T, _ = implicit_tangent(fam, w_star, dw, method, iterations)
        _, dnodes = jax.jvp(lambda delta: fam.retract(w_star, delta).nodes, (jnp.zeros(T.shape),), (T,))
        # the window's data pass through the solve: their tangents are the input's
        return w_star, dw._replace(nodes=dnodes)

    return solved
