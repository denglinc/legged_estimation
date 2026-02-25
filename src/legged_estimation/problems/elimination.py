r"""
Block-bidiagonal QR elimination for chain-structured linear least-squares problems and single-node marginalization:

    [\bar R_j, 0, \bar d_j; A_{jj}, A_{j,j+1}, e_j] = Q_j [R_{jj}, R_{j,j+1}, d_j; 0, \bar R_{j+1}, \bar d_{j+1}]
    \delta_k = -R_{kk}^{-1} d_k,  \delta_j = -R_{jj}^{-1} (d_j + R_{j,j+1} \delta_{j+1})
    \eta^2 = ||A \delta||_2^2 = \sum_j ||d_j||_2^2,  Cov(\delta_k) = (R_{kk}^\top R_{kk})^{-1}

Eliminating node 0 from its incident factors yields the square-root arrival factor (W_0, c_0) without squaring the
condition number via A^\top A.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from legged_estimation.problems.protocol import FactorBlock

PIVOT_TOLERANCE = 1e-10  # relative to the largest pivot of the node


class UndeterminedNode(np.linalg.LinAlgError):
    """Raised when a QR diagonal pivot falls below PIVOT_TOLERANCE relative to the node maximum."""


@dataclass(frozen=True)
class ChainFactors:
    """Block upper-bidiagonal QR square-root factorization and right-hand side of a linearized chain."""

    R_diag: list[np.ndarray]  # diagonal blocks R_jj, shape (d_j, d_j)
    R_next: list[np.ndarray]  # superdiagonal blocks R_{j,j+1}, shape (d_j, d_{j+1}); shape (d_last, 0) at end
    d: list[np.ndarray]  # transformed right-hand sides d_j, shape (d_j,)

    def step(self) -> list[np.ndarray]:
        r"""
        Solves for the Gauss-Newton node increments \delta_j by block back-substitution.
        Returns:
            - increments: list of per-node tangent increments, each shape (d_j,)
        """
        n = len(self.R_diag)
        out: list[np.ndarray] = [np.zeros(0)] * n
        for j in range(n - 1, -1, -1):
            rhs = self.d[j] if j == n - 1 else self.d[j] + self.R_next[j] @ out[j + 1]
            out[j] = -solve_triangular(self.R_diag[j], rhs, lower=False)
        return out

    def step_norm(self) -> float:
        r"""
        Evaluates the Gauss-Newton decrement \eta = ||A \delta||_2 = (\sum_j ||d_j||_2^2)^{1/2}.
        Returns:
            - eta: Gauss-Newton decrement ||A \delta||_2
        """
        return float(np.sqrt(sum(float(v @ v) for v in self.d)))

    def newest_covariance(self) -> np.ndarray:
        r"""
        Evaluates the newest node's marginal covariance (R_{kk}^\top R_{kk})^{-1}, symmetrized.
        Returns:
            - P: newest node posterior covariance matrix, shape (d_last, d_last)
        """
        Ri = solve_triangular(self.R_diag[-1], np.eye(len(self.R_diag[-1])), lower=False)
        P = Ri @ Ri.T
        return 0.5 * (P + P.T)

    def metric(self, increments: list[np.ndarray]) -> float:
        r"""
        Evaluates |A \delta| for arbitrary node increments \delta in the linearized window metric.
        Args:
            - increments: list of per-node tangent increments, each shape (d_j,)
        Returns:
            - dist: Mahalanobis norm |A \delta|
        """
        total = 0.0
        for j, delta in enumerate(increments):
            row = self.R_diag[j] @ delta
            if j + 1 < len(increments):
                row = row + self.R_next[j] @ increments[j + 1]
            total += float(row @ row)
        return float(np.sqrt(total))


def _triangularize(M: np.ndarray) -> np.ndarray:
    """
    Computes the upper-triangular QR factor R of M, zero-padded to at least M.shape[1] rows.
    Args:
        - M: stacked factor matrix, shape (r, c)
    Returns:
        - R: upper-triangular factor, shape (max(r, c), c)
    """
    R = np.linalg.qr(M, mode="r")
    if R.shape[0] < M.shape[1]:
        R = np.vstack([R, np.zeros((M.shape[1] - R.shape[0], M.shape[1]))])
    return R


def _check(R: np.ndarray, node: int) -> None:
    pivots = np.abs(np.diag(R))
    if pivots.size and not pivots.min() > PIVOT_TOLERANCE * pivots.max():
        raise UndeterminedNode(f"Node {node} is not determined by the factors that touch it (pivot ratio "
                               f"{pivots.min() / max(pivots.max(), 1e-300):.1e}).")


def chain_qr(blocks: list[FactorBlock], dims: list[int]) -> ChainFactors:
    """
    Factorizes stacked whitened chain factors node by node via a forward QR sweep.
    Args:
        - blocks: whitened unary and consecutive pairwise factor blocks
        - dims: per-node tangent increment dimensions
    Returns:
        - factors: ChainFactors block upper-bidiagonal QR factorization
    Raises:
        - UndeterminedNode: if any node has a near-zero QR pivot
        - ValueError: if any factor touches non-consecutive nodes
    """
    n = len(dims)
    by_first: list[list[FactorBlock]] = [[] for _ in range(n)]
    for b in blocks:
        if len(b.nodes) > 2 or (len(b.nodes) == 2 and b.nodes[1] != b.nodes[0] + 1):
            raise ValueError(f"A factor touches nodes {b.nodes}: not a chain.")
        by_first[b.nodes[0]].append(b)
    R_diag, R_next, d = [], [], []
    carry_R, carry_d = np.zeros((0, dims[0])), np.zeros(0)
    for j in range(n):
        dj = dims[j]
        dn = dims[j + 1] if j + 1 < n else 0
        M = np.zeros((len(carry_R) + sum(len(b.e) for b in by_first[j]), dj + dn + 1))
        M[: len(carry_R), :dj], M[: len(carry_R), -1] = carry_R, carry_d
        at = len(carry_R)
        for b in by_first[j]:
            to = at + len(b.e)
            M[at:to, :dj], M[at:to, -1] = b.J[0], b.e
            if len(b.nodes) == 2:
                M[at:to, dj : dj + dn] = b.J[1]
            at = to
        R = _triangularize(M)
        _check(R[:dj, :dj], j)
        R_diag.append(R[:dj, :dj])
        R_next.append(R[:dj, dj : dj + dn])
        d.append(R[:dj, -1].copy())
        carry_R, carry_d = R[dj : dj + dn, dj : dj + dn], R[dj : dj + dn, -1]
    return ChainFactors(R_diag, R_next, d)


def eliminate_first(blocks: list[FactorBlock], dim_old: int, keep: list[int]) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Marginalizes node 0 from its incident factors via QR of [A_0, A_1[:, S_0], e].
    Args:
        - blocks: whitened factors touching node 0 (arrival, transition to node 1, kinematics)
        - dim_old: tangent dimension of node 0
        - keep: column indices S_0 of node 1 coupled to node 0 (length q)
    Returns:
        - W0: upper-triangular square-root information on keep columns, shape (q, q)
        - c0: whitened arrival residual offset, shape (q,)
    Raises:
        - UndeterminedNode: if node 0 is underdetermined by its incident factors
    """
    rows = []
    for b in blocks:
        r = len(b.e)
        J1 = b.J[1][:, keep] if len(b.nodes) == 2 else np.zeros((r, len(keep)))
        rows.append(np.hstack([b.J[0], J1, b.e[:, None]]))
    R = _triangularize(np.vstack(rows))
    _check(R[:dim_old, :dim_old], 0)
    q = len(keep)
    return R[dim_old : dim_old + q, dim_old : dim_old + q].copy(), R[dim_old : dim_old + q, -1].copy()
