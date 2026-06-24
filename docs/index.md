# legged_estimation

**`legged_estimation`** is a Python 3.12 and C++17 library for proprioceptive state estimation and noise covariance calibration on legged robots, built on `Eigen`, `Pinocchio`, `JAX`, and `ros2_control`.

## Components

- **Contact front end** ({doc}`source/foundations/contact_gmo`): Causal torque-only Generalized Momentum Observer (GMO) in `Pinocchio` producing normal contact forces, load-normalized hysteresis flags, logistic contact probabilities, interval slip-density multipliers, and swing-phase rotor armature estimates.
- **Extended Kalman filters** ({doc}`source/ekf/index`): Bloesch Observability-Constrained EKF (`bloesch_ekf`) and Hartley $SE_{2+m}(3)$ Contact-Aided Right-Invariant EKF (`hartley_inekf`).
- **Moving horizon estimators and solvers** ({doc}`source/mhe/index`, {doc}`source/mhe/solvers`): Sliding-window Bloesch MHE (`bloesch_mhe`) and Hartley InMHE (`hartley_inmhe`) with QR arrival-cost marginalization, solved via a `C++17` `Eigen` Chain-QR Gauss–Newton kernel (`0` heap allocations after initialization), `NumPy` reference Gauss–Newton, `CasADi`/`Fatrop`, or `acados`.
- **Noise covariance calibration** ({doc}`source/calibration/index`): `JAX` (`float64`) forward-mode AD EKF and Implicit Function Theorem MHE twins optimized against motion-capture velocity and tilt errors using gauge-projected trust-region Levenberg–Marquardt and 1D velocity NEES bisection.
- **Datasets and benchmarks** ({doc}`source/results/index`): `datasets/b1/` (Unitree B1 quadruped, 216 s at 200 Hz) and 33 non-fallen OptiTrack trajectories in `datasets/g1_*/` (Unitree G1 29-DoF humanoid, 500 Hz) tracked via Git LFS, with local import of raw BeyondMimic ROS 2 bags via `scripts/import_takes.py`.
- **Deployment** ({doc}`source/deployment`): Python `OnlineEstimator`, standalone `C++17` `deploy/online_core/`, and ROS 2 Jazzy `ros2_control` `ChainableControllerInterface` plugin for `legged_control2` (`deploy/ros2/`).

## Scope and Limitations

- **Sensors**: Requires an onboard IMU (specific force and angular rate), joint position and velocity encoders, and motor torque measurements. Does not use cameras, LiDAR, terrain maps, or foot-force sensors.
- **Contact and observability model**: Assumes rigid point-foot contacts with white stance slip velocity noise. Absolute 3D world position and yaw about gravity lie in a 4D unobservable subspace and drift over time.
- **Startup requirement**: Requires a stationary flat-ground window (`startup.still_s`, default `2.0 s`) with all contacts loaded to initialize roll, pitch, accelerometer scale, initial gyroscope bias, and contact load shares.

```{toctree}
:hidden:
:maxdepth: 1

Overview <self>
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Getting Started

source/getting_started/installation
source/getting_started/quickstart
source/getting_started/architecture
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Foundations

source/foundations/mathematical_preliminaries
source/foundations/contact_gmo
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: State Estimation

source/ekf/index
source/mhe/index
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Calibration

source/calibration/index
```

```{toctree}
:hidden:
:maxdepth: 2
:caption: Benchmarks & Results

source/results/index
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Deployment & Reference

source/deployment
source/reference/config_cli
source/reference/papers
```

## License

Distributed under the [BSD-3-Clause License](https://github.com/denglinc/legged_estimation/blob/main/LICENSE). See [THIRD_PARTY.md](https://github.com/denglinc/legged_estimation/blob/main/THIRD_PARTY.md) for third-party robot descriptions and dataset notices.
