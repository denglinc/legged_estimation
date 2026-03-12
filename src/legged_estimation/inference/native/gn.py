"""
Cached loader for the compiled C++ Gauss-Newton extension module (_gn) enforcing single-backend process claims,
mapped-library checks, and C++ source-tree SHA-256 parity.
"""

from __future__ import annotations

from functools import lru_cache
from types import ModuleType

from legged_estimation.digests import cpp_tree_digest
from legged_estimation.inference.native.claim import CLAIMED, claim, release
from legged_estimation.inference.native.guard import check_mapped
from legged_estimation.paths import has_source_tree


@lru_cache(maxsize=1)
def load_gn() -> ModuleType:
    """
    Claims the process for "gn", imports the compiled _gn extension, and verifies its cpp/ build digest.
    Returns:
        - module: loaded legged_estimation.inference._gn extension module
    Raises:
        - RuntimeError: if another native backend holds the process or _gn's cpp_digest differs from cpp/
    """
    fresh = not CLAIMED
    claim("gn")
    try:
        check_mapped("gn")
        from legged_estimation.inference import _gn

        check_mapped("gn")
        if has_source_tree():
            built, tree = _gn.build_info()["cpp_digest"], cpp_tree_digest()
            if built != tree:
                raise RuntimeError(f"_gn was built from another tree of cpp/ ({built[:12]}, this one {tree[:12]}): "
                                   "pip install --no-build-isolation --no-deps -e .")
    except BaseException:
        if fresh:
            release("gn")
        raise
    return _gn
