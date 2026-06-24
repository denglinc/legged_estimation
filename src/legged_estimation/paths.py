r"""
Where the repository's inputs and outputs are, and where this machine's solver builds are (configs/machine.yaml, each
directory overridable by an environment variable, LEGGED_<NAME>_DIR).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from legged_estimation.config import Reader, load_yaml

_PACKAGE = Path(__file__).resolve().parent
_SHARE = _PACKAGE / "_share"
REPO_ROOT = _PACKAGE.parents[1]
CONFIGS = REPO_ROOT / "configs" if (REPO_ROOT / "configs").is_dir() else _SHARE / "configs"
DATASETS = REPO_ROOT / "datasets"
ROBOTS = REPO_ROOT / "robots" if (REPO_ROOT / "robots").is_dir() else _SHARE / "robots"
DOCS = REPO_ROOT / "docs"
RESULTS = REPO_ROOT / "results"
BUILD = REPO_ROOT / "build"


def has_source_tree() -> bool:
    return (REPO_ROOT / "CMakeLists.txt").is_file() and (REPO_ROOT / "cpp").is_dir()


def dataset_dir(name: str, datasets_dir: Path = DATASETS) -> Path:
    """
    Resolves a dataset directory under datasets_dir (flat datasets/<name> or grouped datasets/<robot>/<name>).
    Args:
        - name: dataset identifier (e.g. "b1", "g1_arma0_take1", or "g1/g1_arma0_take1")
        - datasets_dir: root datasets directory
    Returns:
        - directory: resolved dataset directory path
    """
    root = Path(datasets_dir)
    direct = root / name
    if (direct / "dataset.yaml").is_file() or direct.exists() or "_" not in name:
        return direct
    grouped = root / name.split("_", 1)[0] / name
    return grouped if grouped.exists() else direct


def iter_dataset_dirs(datasets_dir: Path = DATASETS) -> list[Path]:
    """
    Lists all dataset directories containing dataset.yaml under datasets_dir (flat or one robot level deep).
    Args:
        - datasets_dir: root datasets directory
    Returns:
        - directories: sorted list of dataset directory paths sorted by dataset name
    """
    root = Path(datasets_dir)
    if not root.is_dir():
        return []
    seen: dict[str, Path] = {}
    for pattern in ("*/dataset.yaml", "*/*/dataset.yaml"):
        for yml in sorted(root.glob(pattern)):
            seen.setdefault(yml.parent.name, yml.parent)
    return [seen[k] for k in sorted(seen)]


@dataclass(frozen=True)
class Machine:
    """Local native solver installation paths configured in configs/machine.yaml."""

    acados_dir: Path


def machine() -> Machine:
    """
    Loads local solver installation directories from configs/machine.yaml with LEGGED_<NAME> env overrides.
    Returns:
        - cfg: resolved Machine configuration
    """
    r = Reader(load_yaml(CONFIGS / "machine.yaml"), "configs/machine.yaml")
    dirs = {name: Path(os.environ.get(f"LEGGED_{name.upper()}", r.str(name))).expanduser()
            for name in ("acados_dir",)}
    r.done()
    return Machine(**dirs)
