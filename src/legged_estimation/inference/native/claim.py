"""
Per-process single-backend mutex preventing conflicting BLASFEO/HPIPM/Fatrop shared-library SONAMEs from coexisting in
the same OS process.
"""

from __future__ import annotations

CLAIMED: list[str] = []  # the back-end of this process, at most one entry


def claim(backend: str) -> None:
    """
    Claims the current OS process exclusively for backend.
    Args:
        - backend: native backend identifier ("fatrop", "acados", or "gn")
    Raises:
        - RuntimeError: if a different native backend has already claimed this process
    """
    if CLAIMED and CLAIMED[0] != backend:
        raise RuntimeError(f"this process runs {CLAIMED[0]}: {backend} needs a process of its own (their libraries "
                           "share SONAMEs)")
    if not CLAIMED:
        CLAIMED.append(backend)


def release(backend: str) -> None:
    """
    Releases an active claim if backend initialization failed before mapping any native libraries.
    Args:
        - backend: native backend identifier ("fatrop", "acados", or "gn")
    """
    if CLAIMED == [backend]:
        CLAIMED.clear()
