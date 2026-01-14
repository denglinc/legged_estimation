r"""
Digests with no dependency on the rest of the package: a file's sha256, the digest of the C++ tree that
cpp/CMakeLists.txt embeds in _gn, and the native solver libraries mapped into this process. The robot description, the
kernel's loader, the back-end guard and the provenance record all read these, so this module imports nothing of the
package.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
# the native solver libraries a back-end maps: BLASFEO and Fatrop (CasADi's plugin), acados and HPIPM
NATIVE_PREFIXES = ("libblasfeo", "libfatrop", "libacados.so", "libhpipm")


def sha256(path: Path) -> str:
    """
    Computes the SHA-256 hex digest of a file.
    Args:
        - path: file path to hash
    Returns:
        - digest: hex-encoded SHA-256 digest
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cpp_tree_digest() -> str:
    """
    Computes the SHA-256 hex digest over sorted C++ source and CMake build files embedded in _gn.
    Returns:
        - digest: hex-encoded SHA-256 digest of the C++ tree manifest
    """
    files = [p for p in (REPO_ROOT / "cpp").rglob("*")
             if p.is_file() and (p.suffix in (".hpp", ".cpp", ".c", ".cmake") or p.name == "CMakeLists.txt")]
    files.append(REPO_ROOT / "CMakeLists.txt")
    files.sort(key=lambda p: str(p.relative_to(REPO_ROOT)))
    lines = "".join(f"{p.relative_to(REPO_ROOT)} {sha256(p)}\n" for p in files)
    return hashlib.sha256(lines.encode()).hexdigest()


def mapped_libraries(prefixes: Sequence[str] = NATIVE_PREFIXES) -> dict:
    """
    Reads /proc/self/maps and hashes native solver shared libraries mapped into the current process.
    Args:
        - prefixes: library filename prefixes to match
    Returns:
        - libraries: mapping from resolved library path to SHA-256 hex digest
    """
    found = set()
    try:
        for line in Path("/proc/self/maps").read_text().splitlines():
            parts = line.split(None, 5)
            if len(parts) >= 6 and Path(parts[5]).name.startswith(tuple(prefixes)):
                found.add(os.path.realpath(parts[5]))
    except OSError:
        return {}
    return {p: sha256(Path(p)) for p in sorted(found)}
