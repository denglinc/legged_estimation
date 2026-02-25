r"""
Square-root arrival cost factor shared by both MHE families around a fixed anchor state:

    e_0 = W_0 \xi[S_0] + c_0

Comparisons check W_0^\top W_0 and W_0^\top c_0 because square-root factors are unique only up to orthogonal row
rotations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SqrtArrival:
    r"""Square-root arrival factor e_0 = W_0 \xi[S_0] + c_0 anchored at a reference state."""

    anchor: object  # family state holding the oldest node's contacts
    W0: np.ndarray  # square-root information matrix, shape (r, q)
    S0: np.ndarray  # active coordinate indices into xi, shape (q,)
    c0: np.ndarray  # whitened residual offset, shape (r,)
