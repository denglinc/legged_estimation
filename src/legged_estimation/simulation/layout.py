r"""
The synthetic logs' configuration (configs/simulation/synthetic.yaml): each model's noise values and prior, and the
contact layouts (the hips in B, the trot's groups, the axes that rotate Hartley's kinematic covariances).

A synthetic log is read by the estimators like a robot's: its contacts measured relative to B with a per-sample
covariance. The generators state that covariance R_i directly, and express it through the model's own noise path with
a virtual sensor: three joints per contact, J_i the lower Cholesky factor of R_i over its own three columns, and

    sigma_q^2 = 1
    Sigma_kin = 1e-300 I                         so that (sigma_q^2 J) J^\top + blockdiag(Sigma_kin) = R_i to rounding
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from legged_estimation.config import Reader, load_yaml
from legged_estimation.models.sensors import ImuNoise, KinematicNoise, SlipNoise
from legged_estimation.paths import CONFIGS

if TYPE_CHECKING:
    from legged_estimation.simulation.bloesch import SyntheticLog
    from legged_estimation.simulation.hartley import HartleyLog

VIRTUAL_KINEMATICS = KinematicNoise(sigma2_q=1.0, sigma2_kin=np.full(3, 1e-300))


@dataclass(frozen=True)
class Layout:
    """Nominal body-frame contact geometry, trot alternation groups, and covariance rotation axes."""

    name: str
    hips: np.ndarray  # nominal contact points in B, in m, shape (m, 3)
    trot: tuple[tuple[int, ...], tuple[int, ...]]  # two alternating trot contact index groups
    axes: np.ndarray  # per-contact rotation vectors for Hartley kinematic covariances, shape (m, 3)

    @property
    def m(self) -> int:
        return len(self.hips)

    @property
    def contacts(self) -> tuple[str, ...]:
        return tuple(f"c{i}" for i in range(self.m))


@dataclass(frozen=True)
class WalkLayout:
    """Contact geometry and gait timing parameters for StraightWalk."""

    hips: np.ndarray  # nominal contact points in B, in m, shape (m, 3)
    height: float  # nominal base height above ground, m
    trot: tuple[tuple[int, ...], tuple[int, ...]]  # two alternating contact index groups
    phase_s: float  # stance duration of one trot group, s


@dataclass(frozen=True)
class SyntheticConfig:
    """Parsed synthetic simulation noise parameters, prior variances/stds, and contact layouts."""

    bloesch_imu: ImuNoise
    bloesch_slip: SlipNoise
    bloesch_kin: np.ndarray  # diagonal kinematic variances of contact 0, m^2, shape (3,)
    bloesch_prior_variance: dict[str, float]
    hartley_imu: ImuNoise
    hartley_slip: SlipNoise
    hartley_kin: np.ndarray  # unrotated diagonal kinematic variances of contact 0, m^2, shape (3,)
    hartley_prior_std: dict[str, float]
    layouts: dict[str, Layout]
    straight_walk: WalkLayout


def _imu(r: Reader) -> ImuNoise:
    return ImuNoise(sigma2_a=r.floats("sigma2_a", (3,)), sigma2_w=r.float("sigma2_w"), sigma2_ba=r.float("sigma2_ba"),
                    sigma2_bw=r.float("sigma2_bw"))


def load_synthetic() -> SyntheticConfig:
    """
    Loads and validates configs/simulation/synthetic.yaml.
    Returns:
        - cfg: parsed SyntheticConfig
    """
    r = Reader(load_yaml(CONFIGS / "simulation" / "synthetic.yaml"), "configs/simulation/synthetic.yaml")
    b = r.section("bloesch")
    bn = b.section("noise")
    b_imu = _imu(bn)
    b_slip = SlipNoise(stance=bn.floats("slip_stance", (3,)), swing=bn.floats("slip_swing", (3,)))
    b_kin = bn.floats("sigma2_kin", (3,), positive=True)
    bn.done()
    bp = b.section("prior_variance")
    b_prior = {k: bp.float(k, positive=True) for k in ("p", "v", "theta", "contact", "b_a", "b_w")}
    bp.done()
    b.done()
    h = r.section("hartley")
    hn = h.section("noise")
    h_imu = _imu(hn)
    stance = hn.floats("slip_stance", (3,))
    h_slip = SlipNoise(stance=stance, swing=stance)
    h_slip.isotropic_stance()
    h_kin = hn.floats("sigma2_kin", (3,), positive=True)
    hn.done()
    hp = h.section("prior_std")
    h_prior = {k: hp.float(k, positive=True) for k in ("R", "v", "p", "b_w", "b_a")}
    hp.done()
    h.done()
    layouts = {}
    lr = r.section("layouts")
    for name in lr.keys():
        s = lr.section(name)
        hips = s.table("hips", 3)
        trot = s.int_groups("trot")
        axes = s.table("axes", 3)
        s.done()
        m = len(hips)
        if hips.shape != (m, 3) or axes.shape != (m, 3) or sorted(sum(trot, ())) != list(range(m)) or len(trot) != 2:
            raise ValueError(f"configs/simulation/synthetic.yaml layouts.{name}: hips and axes (m, 3), trot two groups "
                             f"covering every contact once")
        layouts[name] = Layout(name, hips, trot, axes)
    lr.done()
    w = r.section("straight_walk")
    walk = WalkLayout(w.table("hips", 3), w.float("height", positive=True), w.int_groups("trot"),
                      w.float("phase_s", positive=True))
    w.done()
    r.done()
    return SyntheticConfig(b_imu, b_slip, b_kin, b_prior, h_imu, h_slip, h_kin, h_prior, layouts, walk)


def virtual_jacobians(R_contacts: np.ndarray) -> np.ndarray:
    """
    Builds block-diagonal Cholesky virtual joint Jacobians reproducing per-contact kinematic covariances R_contacts.
    Args:
        - R_contacts: per-contact kinematic covariance matrices in m^2, shape (m, 3, 3)
    Returns:
        - J: virtual joint Jacobians with lower Cholesky factor L_i in columns 3 * i : 3 * i + 3, shape (m, 3, 3 * m)
    """
    m = len(R_contacts)
    J = np.zeros((m, 3, 3 * m))
    for i in range(m):
        J[i, :, 3 * i : 3 * i + 3] = np.linalg.cholesky(R_contacts[i])
    return J


def correlated(log: SyntheticLog | HartleyLog, share: float) -> SyntheticLog | HartleyLog:
    r"""
    Introduces cross-contact kinematic noise correlation share^2 L_i L_j^\top (preserving marginal covariances R_i =
    L_i L_i^\top) by transforming existing noise draws without drawing new random numbers.
    Note: Appends 3 shared virtual-joint columns to J; stale joint samples repeat the transformed measurement.
    Args:
        - log: synthetic log drawn with independent virtual kinematics
        - share: shared-joint correlation fraction in [0, 1)
    Returns:
        - out: log with correlated measurements y and virtual Jacobians J of shape (T, m, 3, 3 * m + 3)
    """
    if not 0.0 <= share < 1.0:
        raise ValueError(f"share must be in [0, 1), got {share}")
    inp = log.inputs
    m = inp.y.shape[1]
    L = np.linalg.cholesky(log.R_contacts)  # (m, 3, 3)
    C = np.linalg.cholesky((1.0 - share**2) * np.eye(m) + share**2 * np.ones((m, m)))  # (m, m)
    y = inp.y.copy()
    for k, x in enumerate(log.truth):
        if inp.joint_stale[k]:
            y[k] = y[k - 1]
            continue
        true_y = (x.feet - x.p) @ x.R_WB
        z = np.linalg.solve(L, (inp.y[k] - true_y)[..., None])[..., 0]  # (m, 3)
        y[k] = true_y + (L @ (C @ z)[..., None])[..., 0]  # (m, 3)
    J = np.zeros((m, 3, 3 * m + 3))
    for i in range(m):
        J[i, :, 3 * i : 3 * i + 3] = np.sqrt(1.0 - share**2) * L[i]
        J[i, :, 3 * m :] = share * L[i]
    return replace(log, inputs=replace(inp, y=y, J=np.repeat(J[None], inp.steps, axis=0)))
