"""
Atomic content-addressed build cache under build/cache/<backend>/<key>/.
Builds cache misses in private temporary directories before atomic rename and re-verifies SHA-256 digests of all entry
files recorded in BUILD.json on every cache hit to detect in-place tampering.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

from legged_estimation.paths import BUILD

class BuildFailed(RuntimeError):
    """Exception raised when a native cache entry fails to compile or fails SHA-256 integrity verification."""


def _files(directory: Path) -> dict[str, str]:
    """Computes relative-path SHA-256 hex digests for every file in directory except BUILD.json."""
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "BUILD.json"}


def _check_entry(target: Path) -> None:
    """
    Verifies that target/BUILD.json matches target's directory key and every file's recorded SHA-256 digest.
    Args:
        - target: cache entry directory Path
    Raises:
        - BuildFailed: if BUILD.json is unreadable, key mismatches, or any file was added, deleted, or modified
    """
    try:
        record = json.loads((target / "BUILD.json").read_text())
    except (OSError, ValueError) as failure:
        raise BuildFailed(f"{target}/BUILD.json cannot be read: delete the entry: it is built again") from failure
    if not isinstance(record, dict) or not isinstance(record.get("files"), dict):
        raise BuildFailed(f"{target} holds no sums of its files: delete it: it is built again")
    if record.get("key") != target.name:
        raise BuildFailed(f"{target} was built under the key {record.get('key')}: delete it: it is built again")
    recorded = record["files"]
    found = _files(target)
    for name in sorted(set(recorded) ^ set(found)):
        raise BuildFailed(f"{target}/{name} is not what the build left: delete the entry: it is built again")
    for name, digest in recorded.items():
        if found[name] != digest:
            raise BuildFailed(f"{target}/{name} changed after its build: delete the entry: it is built again")


def entry(backend: str, key: str, build: Callable[[Path], dict]) -> Path:
    """
    Resolves a verified cache directory build/cache/<backend>/<key>, building and publishing it atomically on a miss.
    Args:
        - backend: backend namespace subdirectory (e.g. "acados")
        - key: content-addressed SHA-256 hex key
        - build: builder callable populating a temporary directory Path and returning BUILD.json metadata
    Returns:
        - target: verified cache entry directory Path
    Raises:
        - BuildFailed: if building fails or an existing cache entry fails integrity verification
    """
    target = BUILD / "cache" / backend / key
    if (target / "BUILD.json").exists():
        _check_entry(target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=target.parent))
    try:
        record = build(tmp)
        (tmp / "BUILD.json").write_text(json.dumps({"key": key, **record, "files": _files(tmp)}, indent=1,
                                                   sort_keys=True))
        try:
            os.rename(tmp, target)
        except OSError:  # another process got there first, with the same build
            if not (target / "BUILD.json").exists():
                raise
            _check_entry(target)
    except (OSError, ValueError, subprocess.SubprocessError) as failure:
        raise BuildFailed(f"the {backend} build {key[:12]} failed: {failure}") from failure
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return target
