"""
Compiler toolchain fingerprinting and ELF dynamic-section inspection for reproducible native solver build-cache keys.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

from legged_estimation.inference.native.cache import BuildFailed
from legged_estimation.paths import REPO_ROOT

CPP_DIR = REPO_ROOT / "cpp"
COMPILE_ENVIRONMENT = ("CC", "CXX", "CFLAGS", "CXXFLAGS", "CPPFLAGS", "LDFLAGS")  # what CMake reads from outside


def toolchain_identity() -> dict:
    """
    Captures C/C++ compiler versions, CMake version, -march=native target flags digest, and CMake env variables.
    Returns:
        - identity: dictionary of toolchain version strings, target_sha256, and environment flag values
    Raises:
        - BuildFailed: if a compiler or CMake executable cannot be invoked
    """
    plain = {**os.environ, "COLUMNS": "80", "LC_ALL": "C"}

    def output(*cmd: str) -> str:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL,
                              env=plain).stdout

    cxx, cc = os.environ.get("CXX") or "c++", os.environ.get("CC") or "cc"
    try:
        try:
            target_sha256 = hashlib.sha256(output(cxx, "-march=native", "-Q", "--help=target").encode()).hexdigest()
        except subprocess.CalledProcessError:
            target_sha256 = ""
        return {"c++": output(cxx, "--version").splitlines()[0], "cc": output(cc, "--version").splitlines()[0],
                "cmake": output("cmake", "--version").splitlines()[0], "target_sha256": target_sha256,
                **{name: os.environ.get(name, "") for name in COMPILE_ENVIRONMENT}}
    except (OSError, subprocess.SubprocessError) as failure:
        raise BuildFailed(f"the toolchain cannot be read: {failure}") from failure


def dynamic_section(library: Path) -> dict:
    """
    Extracts ELF NEEDED shared-library names and RUNPATH directories from library via readelf -d.
    Args:
        - library: path to an ELF shared object file
    Returns:
        - section: dictionary with keys "needed" (list of SONAME strings) and "runpath" (list of directory strings)
    """
    text = subprocess.run(["readelf", "-d", str(library)], capture_output=True, text=True, check=True).stdout
    needed = re.findall(r"\(NEEDED\).*\[(.+?)\]", text)
    runpath = re.findall(r"\(RUNPATH\).*\[(.+?)\]", text)
    return {"needed": needed, "runpath": runpath[0].split(":") if runpath else []}
