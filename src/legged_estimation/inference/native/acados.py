"""
Content-addressed compilation, global library loading, and cache management for generated acados C solvers.
Hashes symbolic C code, serialized AcadosOcp metadata, template sources, t_renderer binary, CasADi version, CMake
flags, acados shared libraries, and compiler toolchain identity prior to atomic private-directory compilation.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import casadi as ca

from legged_estimation.inference.native.cache import entry
from legged_estimation.inference.native.claim import CLAIMED, claim, release
from legged_estimation.inference.native.guard import check_mapped
from legged_estimation.inference.native.toolchain import CPP_DIR, dynamic_section, toolchain_identity
from legged_estimation.paths import REPO_ROOT, machine

if TYPE_CHECKING:
    from acados_template import AcadosOcp

FLAGS_FILE = CPP_DIR / "flags.cmake"  # the native compile flags, in one place
CMAKE_OPTIONS = "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"  # for the check of what was compiled with what
LIBRARIES = ("libblasfeo.so", "libhpipm.so", "libacados.so")  # in the order they depend on each other
PUBLISHED = "/published"  # the export directory a key is computed with: where an entry lies is not what it is
_LOADED: list[ctypes.CDLL] = []  # they stay mapped


def _renderer() -> Path:
    """
    Resolves and verifies the acados Tera template renderer binary from TERA_PATH or build/tools/t_renderer.
    Returns:
        - renderer: verified filesystem Path to t_renderer
    Raises:
        - ValueError: if the renderer binary does not exist
    """
    renderer = Path(os.environ.get("TERA_PATH") or REPO_ROOT / "build" / "tools" / "t_renderer")
    if not renderer.is_file():
        raise ValueError(f"TERA_PATH must name a copy of acados's t_renderer (README.md, Install), got {renderer}")
    return renderer


def compile_flags() -> tuple[str, ...]:
    """
    Reads the LEGGED_NATIVE_FLAGS compiler flag list from cpp/flags.cmake.
    Returns:
        - flags: tuple of C/C++ compiler flag strings
    Raises:
        - ValueError: if cpp/flags.cmake does not define LEGGED_NATIVE_FLAGS
    """
    found = re.search(r'set\(LEGGED_NATIVE_FLAGS "([^"]+)"', FLAGS_FILE.read_text())
    if found is None:
        raise ValueError(f"{FLAGS_FILE} does not set LEGGED_NATIVE_FLAGS")
    return tuple(found.group(1).split(";"))


def template() -> ModuleType:
    """
    Configures TERA_PATH and ACADOS_SOURCE_DIR without writing bytecode and imports acados_template.
    Returns:
        - acados_template: imported acados_template module
    Raises:
        - ValueError: if t_renderer cannot be resolved
    """
    os.environ["TERA_PATH"] = str(_renderer())
    os.environ["ACADOS_SOURCE_DIR"] = str(machine().acados_dir)
    sys.dont_write_bytecode = True
    import acados_template

    return acados_template


def load_libraries() -> None:
    """
    Claims the current process for acados, verifies mapped libraries, and loads BLASFEO, HPIPM, and acados RTLD_GLOBAL.
    """
    fresh = not CLAIMED
    claim("acados")
    try:
        check_mapped("acados")
    except BaseException:
        if fresh:
            release("acados")
        raise
    if not _LOADED:
        directory = machine().acados_dir / "lib"
        handles = [ctypes.CDLL(str(directory / name), mode=ctypes.RTLD_GLOBAL) for name in LIBRARIES]
        _LOADED.extend(handles)
    check_mapped("acados")


def keep_mapped(library: Path) -> None:
    """
    Retains an open CDLL handle to a generated solver library for the lifetime of the process.
    Args:
        - library: path to the compiled acados solver shared library
    """
    if not any(lib._name == str(library) for lib in _LOADED):
        _LOADED.append(ctypes.CDLL(str(library)))


def _template_digest() -> str:
    """Computes a deterministic SHA-256 hex digest over all source files in acados_template."""
    root = Path(template().__file__).parent
    h = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            h.update(path.relative_to(root).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def _compiled_with_the_flags(commands: Path) -> None:
    """
    Verifies that every compile command in compile_commands.json includes all LEGGED_NATIVE_FLAGS.
    Args:
        - commands: path to CMake compile_commands.json
    Raises:
        - ValueError: if any translation unit was compiled without the required flags
    """
    flags = compile_flags()
    for command in json.loads(commands.read_text()):
        if not all(flag in command["command"].split() for flag in flags):
            raise ValueError(f"{command['file']} was compiled without {flags}: {command['command']}")


@contextlib.contextmanager
def _output_to(log: Path) -> Iterator[None]:
    """Redirects Python and OS-level stdout/stderr file descriptors to log across child build processes."""
    sys.stdout.flush()
    sys.stderr.flush()
    with open(log, "w") as out, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        saved = os.dup(1), os.dup(2)
        try:
            os.dup2(out.fileno(), 1)
            os.dup2(out.fileno(), 2)
            yield
        finally:
            out.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])


def _description(ocp: AcadosOcp) -> str:
    """Applies native compile flags, finalizes ocp consistency, and serializes ocp.to_dict() to canonical JSON."""
    ocp.code_gen_options.ext_fun_compile_flags = " ".join(compile_flags())
    ocp.make_consistent(verbose=False)
    return json.dumps(ocp.to_dict(), default=template().make_object_json_dumpable, sort_keys=True)


def solver_directory(name: str, code: str, record: Mapping, make_ocp: Callable[[str], object]) -> Path:
    """
    Resolves or atomically compiles the content-addressed build-cache directory for an acados solver.
    Args:
        - name: C-identifier solver name
        - code: generated C source text of the symbolic stage function
        - record: solver metadata mapping recorded in BUILD.json
        - make_ocp: factory callable taking an export directory string and returning an AcadosOcp
    Returns:
        - directory: verified build-cache directory Path holding generated C sources and shared library
    """
    where = machine().acados_dir
    toolchain = toolchain_identity()
    h = hashlib.sha256(code.encode())
    h.update(_description(make_ocp(PUBLISHED)).encode())
    h.update(_template_digest().encode())
    h.update(_renderer().read_bytes())
    h.update(ca.CasadiMeta.version().encode())
    h.update(CMAKE_OPTIONS.encode())
    h.update((where / "BUILD_STAMP").read_bytes())
    for library in LIBRARIES:
        h.update((where / "lib" / library).read_bytes())
    h.update(repr(sorted(toolchain.items())).encode())

    def build(directory: Path) -> dict:
        acados = template()
        log = directory / "build.log"
        ocp = make_ocp(str(directory))
        ocp.code_gen_options.json_file = str(directory / "acados_ocp.json")
        builder = acados.ocp_get_default_cmake_builder()
        builder.additional_cmake_options = CMAKE_OPTIONS
        builder.build_dir = str(directory / "cmake")
        here = os.getcwd()
        try:
            with _output_to(log):
                _description(ocp)
                acados.AcadosOcpSolver.generate(ocp, cmake_builder=builder, verbose=True)
                acados.AcadosOcpSolver.build(str(directory), with_cython=False, cmake_builder=builder, verbose=True)
        except (SystemExit, RuntimeError, TypeError, AttributeError) as failure:
            raise ValueError(f"the template failed ({failure!r}): {log.read_text()[-2000:]}") from failure
        finally:
            os.chdir(here)
        library = directory / f"libacados_ocp_solver_{name}.so"
        if not library.exists():
            raise ValueError(f"the build made no {library.name}: {log.read_text()[-2000:]}")
        _compiled_with_the_flags(directory / "cmake" / "compile_commands.json")
        section = dynamic_section(library)
        if "libacados.so" not in section["needed"] or any(n.startswith("libfatrop") for n in section["needed"]):
            raise ValueError(f"{library.name} links {section['needed']}")
        shutil.rmtree(directory / "cmake")
        return {"name": name, "options": dict(record), "toolchain": toolchain, "compile_flags": list(compile_flags()),
                "casadi": ca.CasadiMeta.version(),
                "renderer_sha256": hashlib.sha256(_renderer().read_bytes()).hexdigest(), **section}

    return entry("acados", h.hexdigest(), build)
