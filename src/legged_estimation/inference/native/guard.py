"""
Shared-library mapping guard inspecting /proc/self/maps to ensure only the active backend's Fatrop, HPIPM, and BLASFEO
binaries are mapped into the process address space.
"""

from __future__ import annotations

import sys
from pathlib import Path

from legged_estimation.digests import mapped_libraries
from legged_estimation.paths import machine


def expected_libraries(backend: str) -> set[Path]:
    """
    Returns the set of canonical shared-library Paths permitted to be mapped for backend.
    Args:
        - backend: native backend identifier ("fatrop", "acados", or "gn")
    Returns:
        - allowed: resolved filesystem Paths of permitted solver libraries (empty set for "gn")
    """
    if backend == "fatrop":
        conda = Path(sys.prefix) / "lib"
        return {(conda / "libfatrop.so").resolve(), (conda / "libblasfeo.so").resolve()}
    if backend == "acados":
        m = machine()
        return {(m.acados_dir / "lib" / name).resolve() for name in ("libblasfeo.so", "libhpipm.so", "libacados.so")}
    if backend == "gn":
        return set()
    raise ValueError(f"no libraries are known for the back-end {backend!r}")


def check_mapped(backend: str, mapped: set[Path] | None = None) -> set[Path]:
    """
    Verifies that all solver shared libraries currently mapped in the process belong to backend.
    Args:
        - backend: native backend identifier ("fatrop", "acados", or "gn")
        - mapped: optional pre-collected set of mapped library Paths (defaults to /proc/self/maps)
    Returns:
        - found: verified set of mapped solver library Paths
    Raises:
        - RuntimeError: if any mapped solver library does not belong to expected_libraries(backend)
    """
    found = {Path(p) for p in mapped_libraries()} if mapped is None else mapped
    others = found - expected_libraries(backend)
    if others:
        raise RuntimeError(f"{backend} expects {sorted(map(str, expected_libraries(backend)))}, this process also maps "
                           f"{sorted(map(str, others))}: one back-end per process")
    return found
