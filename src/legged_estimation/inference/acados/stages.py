r"""
Generated-C acados Gauss-Newton SQP stage wrapper backed by PARTIAL_CONDENSING_HPIPM over whitened NONLINEAR_LS costs.
Compiles code once for up to STAGES = 64 intervals (plus a dedicated N = 0 single-state solver with square-root
Riccati factorization), resizing active stages via unit time steps so each QP Hessian equals J^\top J of the window.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import casadi as ca
import numpy as np

from legged_estimation.inference.native.acados import keep_mapped, load_libraries, solver_directory, template
from legged_estimation.inference.native.guard import check_mapped
from legged_estimation.problems.symbolic import Stages, stages

if TYPE_CHECKING:
    from acados_template import AcadosOcp

STAGES = 64  # intervals at code generation, the longest window these solvers hold (the estimator files set N = 10);
# a solver is first created at this length, then recreated at the window's
ITERATION_CAP = 200  # cannot be raised after code generation; lowered at run time
GENERATOR_OPTIONS = {"with_header": True, "casadi_int": "int"}
SUCCESS, NOT_A_NUMBER, AT_THE_CAP, QP_FAILED = 0, 1, 2, 4  # acados/utils/types.h return_values_t
STATUS_NAMES = {SUCCESS: "Success", NOT_A_NUMBER: "NotANumber", AT_THE_CAP: "MaxIterExceeded", QP_FAILED: "QpFailed"}
_QP_SOLVER = "PARTIAL_CONDENSING_HPIPM"


@lru_cache(maxsize=None)
def _stages(family: str, m: int) -> Stages:
    return stages(family, m)


def _code(stage: Stages, name: str) -> str:
    code = ca.CodeGenerator("stages.c", GENERATOR_OPTIONS)
    code.add(stage.function(name))
    return code.dump()


def make_ocp(family: str, m: int, one_state: bool, name: str, directory: str) -> AcadosOcp:
    """
    Constructs an unregularized fixed-step Gauss-Newton SQP AcadosOcp specification for a symbolic stage family.
    Args:
        - family: model family ("bloesch" or "hartley")
        - m: contact count (Bloesch) or total contact slots (Hartley)
        - one_state: whether to build the N = 0 terminal-only single-state OCP
        - name: C-identifier solver name
        - directory: target C code export directory
    Returns:
        - ocp: configured AcadosOcp specification
    Raises:
        - ValueError: if family or m is rejected by problems.symbolic.stages
    """
    acados = template()
    s = _stages(family, m)
    model = acados.AcadosModel()
    model.name, model.x, model.p, model.p_global = name, s.z, s.p, s.p_global
    model.u = ca.SX.sym("v", 0) if one_state else s.v
    ocp = acados.AcadosOcp()
    ocp.model, ocp.name = model, name
    ocp.code_gen_options.code_export_directory = directory
    cost = ocp.cost
    if one_state:
        model.disc_dyn_expr = s.z
        model.cost_y_expr_e = s.alone
    else:
        model.disc_dyn_expr = s.v
        model.cost_y_expr_0, model.cost_y_expr, model.cost_y_expr_e = s.first, s.middle, s.last
        cost.cost_type_0 = cost.cost_type = "NONLINEAR_LS"
        ny0, ny = s.first.shape[0], s.middle.shape[0]
        cost.W_0, cost.yref_0, cost.W, cost.yref = np.eye(ny0), np.zeros(ny0), np.eye(ny), np.zeros(ny)
    cost.cost_type_e = "NONLINEAR_LS"
    nye = model.cost_y_expr_e.shape[0]
    cost.W_e, cost.yref_e = np.eye(nye), np.zeros(nye)
    # loaded at creation and overwritten before every solve; not a number would stop the template's renderer
    ocp.parameter_values = np.ones(s.p.shape[0])
    ocp.p_global_values = np.ones(s.p_global.shape[0])
    o = ocp.solver_options
    N = 0 if one_state else STAGES
    o.N_horizon = N
    if N > 0:
        o.tf = float(N)
    o.cost_scaling = np.ones(N + 1)
    o.integrator_type = "DISCRETE"
    o.nlp_solver_type = "SQP"
    o.hessian_approx = "GAUSS_NEWTON"
    o.regularize_method = "NO_REGULARIZE"
    o.globalization = "FIXED_STEP"
    o.qp_solver = _QP_SOLVER
    if N > 0:
        o.qp_solver_cond_N = N
    o.qp_solver_ric_alg = o.qp_solver_cond_ric_alg = 1 if one_state else 0
    o.nlp_solver_max_iter = ITERATION_CAP
    o.eval_residual_at_max_iter = False
    o.nlp_solver_tol_min_step_norm = 0.0  # disable minimum step-norm termination
    o.print_level = 0
    return ocp


def solver_name(family: str, m: int, one_state: bool) -> str:
    return f"legged_{family}_m{m}_{'one' if one_state else 'stages'}"


@lru_cache(maxsize=None)
def directory_of(family: str, m: int, one_state: bool) -> Path:
    """
    Resolves or compiles the cached acados C solver directory without loading its shared library.
    Args:
        - family: model family ("bloesch" or "hartley")
        - m: contact count or total contact slots
        - one_state: whether to resolve the N = 0 single-state solver
    Returns:
        - directory: build-cache directory Path containing compiled acados solver artifacts
    """
    name = solver_name(family, m, one_state)
    options = {"family": family, "m": m, "hessian": "GAUSS_NEWTON", "one_state": one_state, "stages": STAGES,
               "iteration_cap": ITERATION_CAP, "qp_solver": _QP_SOLVER}
    return solver_directory(name, _code(_stages(family, m), "stages"), options,
                            lambda where: make_ocp(family, m, one_state, name, where))


class StageSolver:
    """Compiled acados AcadosOcpSolver instance configured for an n-node window of a given model family."""

    def __init__(self, family: str, m: int, n: int) -> None:
        """
        Loads or builds the cached acados shared library and instantiates an n-state AcadosOcpSolver.
        Args:
            - family: model family ("bloesch" or "hartley")
            - m: contact count or total contact slots
            - n: number of states in the window (1 <= n <= STAGES + 1)
        Raises:
            - ValueError: if n - 1 exceeds STAGES
        """
        if n - 1 > STAGES:
            raise ValueError(f"a window of {n} states is longer than the {STAGES} intervals of the generated code")
        load_libraries()
        one_state = n == 1
        s = _stages(family, m)
        self.n, self.d = n, s.z.shape[0]
        self.np, self.npg = s.p.shape[0], s.p_global.shape[0]
        name = solver_name(family, m, one_state)
        where = directory_of(family, m, one_state)
        keep_mapped(where / f"libacados_ocp_solver_{name}.so")
        acados = template()
        self.solver = acados.AcadosOcpSolver(make_ocp(family, m, one_state, name, str(where)),
                                             generate=False, build=False, check_reuse_possible=False, verbose=False)
        check_mapped("acados")
        if not one_state and n - 1 != STAGES:
            self.solver.set_new_time_steps(np.ones(n - 1))
        # HPIPM's residuals after a solve, which acados never reads; acados_template's options_set does not hold it
        s = self.solver
        off = ctypes.c_int(0)
        s.acados_lib.ocp_nlp_solver_opts_set(s.nlp_config, s.nlp_opts, b"qp_comp_res_exit", ctypes.byref(off))
        self.x, self.u, self.pi = np.zeros(n * self.d), np.zeros((n - 1) * self.d), np.zeros((n - 1) * self.d)

    def options(self, max_iterations: int, tolerance: float) -> None:
        """
        Configures acados SQP maximum iteration count and uniform KKT residual tolerances.
        Args:
            - max_iterations: SQP iteration cap per solve
            - tolerance: uniform threshold for tol_stat, tol_eq, tol_ineq, and tol_comp (0 runs to cap)
        """
        self.solver.options_set("max_iter", int(max_iterations))
        for field in ("tol_stat", "tol_eq", "tol_ineq", "tol_comp"):
            self.solver.options_set(field, float(tolerance))

    def solve(self, parameters: np.ndarray, p_global: np.ndarray, x: np.ndarray | None = None,
              u: np.ndarray | None = None, pi: np.ndarray | None = None) -> int:
        """
        Solves one parameterized window from zero (or user-supplied) primal/dual iterates and stores self.x/u/pi.
        Args:
            - parameters: per-stage parameter array, shape (n, np)
            - p_global: global arrival parameter vector, shape (npg,)
            - x: optional initial scaled state increments, shape (n * d,)
            - u: optional initial scaled control variables, shape ((n - 1) * d,)
            - pi: optional initial dynamics multipliers, shape ((n - 1) * d,)
        Returns:
            - status: acados SQP integer return status code
        Raises:
            - ValueError: if parameters or p_global shapes do not match (n, np) and (npg,)
        """
        if np.shape(parameters) != (self.n, self.np) or np.shape(p_global) != (self.npg,):
            raise ValueError(f"a window of {self.n} states needs parameters of shape ({self.n}, {self.np}) and "
                             f"p_global of {self.npg}, got {np.shape(parameters)} and {np.shape(p_global)}")
        s, nu = self.solver, (self.n - 1) * self.d
        s.set_flat("p", np.ravel(np.asarray(parameters, dtype=float)))
        s.set_p_global_and_precompute_dependencies(np.ascontiguousarray(p_global, dtype=np.float64))
        s.set_flat("x", np.zeros(self.n * self.d) if x is None else np.asarray(x, dtype=float))
        if self.n > 1:
            s.set_flat("u", np.zeros(nu) if u is None else np.asarray(u, dtype=float))
            s.set_flat("pi", np.zeros(nu) if pi is None else np.asarray(pi, dtype=float))
        status = s.solve()
        self.x = s.get_flat("x")  # (n * d,)
        if self.n > 1:
            self.u, self.pi = s.get_flat("u"), s.get_flat("pi")
        return status

    def iterations(self) -> int:
        return int(self.solver.get_stats("nlp_iter"))
