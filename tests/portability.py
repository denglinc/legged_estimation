r"""
What a test needs that this machine may lack, and whether it holds it. A test whose need is missing skips, saying what
is missing (tests/conftest.py pytest_runtest_setup).

    gn       the custom kernel's module, built from this cpp/ tree
    fatrop   conda's CasADi with its Fatrop plugin
    acados   the acados build, acados_template and TERA_PATH
    machine  both: the native layer's tests that build with the real solver builds but load none
    b1       datasets/b1's Zarr store (git lfs pull)
    g1       locally imported BeyondMimic G1 stores (scripts/import_takes.py)
"""

from __future__ import annotations

import functools
import importlib.util
import os
import sys
from pathlib import Path

from legged_estimation import provenance
from legged_estimation.data.dataset import is_lfs_pointer
from legged_estimation.paths import DATASETS, REPO_ROOT, iter_dataset_dirs, machine

NEEDS = ("gn", "fatrop", "acados", "machine", "b1", "g1")


@functools.cache
def missing(need: str) -> tuple[str, ...]:
    """
    Lists missing host prerequisites for need (empty tuple when all prerequisites are satisfied).
    Args:
        - need: capability identifier in NEEDS
    Returns:
        - items: tuple of human-readable missing prerequisite descriptions
    """
    if need == "fatrop":
        lib = Path(sys.prefix) / "lib"
        out = [str(lib / name) for name in ("libfatrop.so", "libcasadi_nlpsol_fatrop.so") if not (lib / name).exists()]
    elif need == "acados":
        m = machine()
        out = [] if (m.acados_dir / "BUILD_STAMP").exists() else [f"{m.acados_dir}/BUILD_STAMP"]
        out += [] if importlib.util.find_spec("acados_template") else ["acados_template, importable"]
        tera = os.environ.get("TERA_PATH")
        out += [] if tera and Path(tera).is_file() else ["TERA_PATH, a file (environment.yml)"]
    elif need == "gn":
        native = provenance.native_build()
        gn = native["gn"]
        if gn is None or "missing" in gn:
            out = ["the custom kernel's module legged_estimation.inference._gn (pip install -e .)"]
        elif native["cpp_tree_digest"] is not None and gn.get("cpp_digest") != native["cpp_tree_digest"]:
            out = ["a _gn built from this cpp/ tree (pip install -e .)"]
        else:
            out = []
    elif need == "machine":
        out = list(missing("fatrop")) + list(missing("acados"))
    elif need == "b1":
        attrs = DATASETS / "b1" / "b1.zarr" / ".zattrs"
        out = [] if attrs.exists() and not is_lfs_pointer(attrs) else ["datasets/b1/b1.zarr (git lfs pull)"]
    elif need == "g1":
        has_g1 = any(
            d.name.startswith("g1_") and (d / f"{d.name}.zarr" / ".zattrs").exists()
            and not is_lfs_pointer(d / f"{d.name}.zarr" / ".zattrs")
            for d in iter_dataset_dirs(DATASETS))
        out = [] if has_g1 else ["datasets/g1/g1_* (git lfs pull or scripts/import_takes.py)"]
    else:
        raise ValueError(f"no need {need!r}; the needs are {NEEDS}")
    return tuple(out)


def skip_reason(markers: set[str]) -> str | None:
    """
    Formats a pytest skip reason for the first unsatisfied capability marker in markers, or None if runnable.
    Args:
        - markers: pytest marker names attached to a test item
    Returns:
        - reason: formatted skip message, or None when all marker needs are satisfied
    """
    for need in NEEDS:
        if need in markers and missing(need):
            return f"needs {need}: {', '.join(missing(need)[:3])}" + (" ..." if len(missing(need)) > 3 else "")
    return None


def locked_environment(prefix: Path | None = None, lock: Path | None = None) -> bool:
    """
    Checks whether prefix's conda-meta packages match environment.lock.txt one-for-one.
    Args:
        - prefix: conda environment root directory (default: sys.prefix)
        - lock: explicit conda lockfile path (default: environment.lock.txt)
    Returns:
        - matched: True if installed conda packages match lock exactly
    """
    meta = Path(sys.prefix if prefix is None else prefix) / "conda-meta"
    lock = REPO_ROOT / "environment.lock.txt" if lock is None else lock
    if not meta.is_dir() or not lock.exists():
        return False
    installed = {p.stem for p in meta.glob("*.json")}
    wanted = set()
    for line in lock.read_text().splitlines():
        if line.startswith("https://"):
            name = line.split("#", 1)[0].rsplit("/", 1)[-1]
            wanted.add(name.removesuffix(".conda").removesuffix(".tar.bz2"))
    return bool(wanted) and installed == wanted
