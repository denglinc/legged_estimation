"""
On-demand window solver factory loading at most one native backend per process to prevent SONAME collisions.
"""

from __future__ import annotations

from collections.abc import Mapping

from legged_estimation.inference.policies import BloeschGN, Converged, Fixed, P3

SOLVERS = ("reference_gn", "fatrop", "acados", "gn")


def solver_and_options(name: str, family: str, policy: Converged | P3 | BloeschGN | Fixed,
                       settings: Mapping | None = None) -> tuple[object, object]:
    """
    Instantiates a named WindowSolver backend and its corresponding options object for a model family.
    Args:
        - name: solver identifier in ("reference_gn", "fatrop", "acados", "gn")
        - family: model family ("bloesch" or "hartley")
        - policy: Gauss-Newton stopping policy for step-by-step and outer-QP loops
        - settings: backend-specific options mapping for internal Bloesch NLP solvers (None for reference_gn/gn)
    Returns:
        - solver: instantiated WindowSolver backend
        - options: backend-specific solver options instance
    """
    if name == "reference_gn":
        from legged_estimation.inference.reference_gn import ReferenceGN, ReferenceOptions

        return ReferenceGN(), ReferenceOptions(policy)
    if name == "fatrop":
        if family == "hartley":
            from legged_estimation.inference.fatrop.hartley import FatropHartley, FatropHartleyOptions

            return FatropHartley(), FatropHartleyOptions(policy)
        from legged_estimation.inference.fatrop.bloesch import FatropBloesch, FatropBloeschOptions

        return FatropBloesch(), FatropBloeschOptions(**settings)
    if name == "acados":
        if family == "hartley":
            from legged_estimation.inference.acados.hartley import AcadosHartley, AcadosHartleyOptions

            return AcadosHartley(), AcadosHartleyOptions(policy)
        from legged_estimation.inference.acados.bloesch import AcadosBloesch, AcadosBloeschOptions

        return AcadosBloesch(), AcadosBloeschOptions(**settings)
    if name == "gn":
        from legged_estimation.inference.gn import GnOptions, GnWindowSolver

        return GnWindowSolver(), GnOptions(policy)
    raise ValueError(f"no window solver {name!r}; one of {SOLVERS}")
