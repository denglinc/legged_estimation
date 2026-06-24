# legged_estimation

[![arXiv](https://img.shields.io/badge/arXiv-2510.11539v6-b31b1b.svg)](https://arxiv.org/pdf/2510.11539v6)
[![Docs](https://img.shields.io/badge/Docs-legged__estimation-0e8a6d.svg)](https://denglinc.github.io/legged_estimation/)

**`legged_estimation`** is a Python 3.12 and C++17 library for proprioceptive state estimation and noise covariance calibration on legged robots, built on `Eigen`, `Pinocchio`, `JAX`, and `ros2_control`.

## Components

- **Contact front end**: Causal torque-only Generalized Momentum Observer (GMO) in `Pinocchio` (`src/legged_estimation/data/frontend.py`, `deploy/online_core/src/torque_frontend.cpp`) producing normal contact forces, hysteresis stance flags, logistic contact probabilities, slip-variance multipliers, and swing-phase rotor armature estimates.
- **State estimators**:
  - Bloesch Observability-Constrained Extended Kalman Filter (`bloesch_ekf`) and sliding-window Moving Horizon Estimator (`bloesch_mhe`).
  - Hartley $SE_{2+m}(3)$ Contact-Aided Right-Invariant EKF (`hartley_inekf`) and sliding-window Invariant MHE (`hartley_inmhe`).
- **MHE solvers**: `C++17` `Eigen` Chain-QR Gauss–Newton kernel (`cpp/`, `0` heap allocations after initialization), `NumPy` reference Chain-QR Gauss–Newton, `CasADi`/`Fatrop`, and `acados` (`HPIPM`).
- **Noise covariance calibration**: `JAX` (`float64`) differentiable EKF (forward-mode AD via `jax.jvp`) and MHE (Implicit Function Theorem) twins optimized against motion-capture velocity and tilt residuals with trust-region Levenberg–Marquardt and 1D velocity NEES bisection (`src/legged_estimation/differentiable/`, `scripts/train.py`).
- **Datasets**: `datasets/b1/` (Unitree B1 quadruped, 216 s at 200 Hz) and `datasets/g1/` (33 non-fallen BeyondMimic Unitree G1 29-DoF OptiTrack trajectories, 500 Hz), tracked via Git LFS. Raw BeyondMimic ROS 2 bags can also be imported locally via `scripts/import_takes.py`.
- **Deployment targets**: Standalone `C++17` library (`deploy/online_core/`, `Eigen` + `Pinocchio` + `yaml-cpp`, no ROS dependencies) and ROS 2 Jazzy `ros2_control` `ChainableControllerInterface` plugin for `legged_control2` (`deploy/ros2/`).

## Scope and Limitations

- **Sensor requirements**: Requires an onboard IMU (3-axis specific force and 3-axis angular rate), joint position and velocity encoders, and motor torque measurements. No camera, LiDAR, terrain map, or foot-force sensor is used.
- **Contact and observability model**: Models contacts as rigid point feet subject to white slip velocity noise in stance. Absolute 3D world position and yaw about gravity are unobservable from proprioception and accumulate drift over time (including vertical height drift without external terrain sensing).
- **Startup condition**: Requires a stationary flat-ground window (`startup.still_s`, default `2.0 s`) with all contacts loaded on the ground to initialize roll, pitch, accelerometer scale, initial gyroscope bias, and contact load shares.

## Repository Layout

```text
legged_estimation/
├── src/legged_estimation/   # Python library: Lie groups, Bloesch & Hartley models, EKF/MHE, JAX twins
├── cpp/                     # C++17 Eigen Chain-QR Gauss-Newton MHE kernel and nanobind extension
├── deploy/                  # Standalone C++17 online library (online_core/) and ROS 2 Jazzy packages (ros2/)
├── configs/ & robots/       # Estimator configs, stopping policies, Unitree B1 & G1 URDFs and noise YAMLs
├── datasets/                # Unitree B1 log (b1/) and 33 BeyondMimic Unitree G1 OptiTrack takes (g1/) via Git LFS
├── scripts/                 # CLI scripts: run.py, train.py, check.py, frontend.py, report.py, import_takes.py
└── docs/                    # Sphinx documentation source
```

## Installation

Requires Linux `x86-64` (or `aarch64` with `-DLEGGED_NATIVE_ARCH=OFF`), a `C++17` compiler (`g++` or `clang++`), `git-lfs`, and `mamba` or `conda`.

```bash
git clone https://github.com/denglinc/legged_estimation.git
cd legged_estimation
git lfs install --local && git lfs pull              # fetch datasets/b1/ and datasets/g1/ stores

mamba env create -f environment.yml && conda activate legged
pip install --no-build-isolation --no-deps -e .      # Python package and C++17 GN extension

# Optional: JAX CPU (float64) for noise covariance calibration (scripts/train.py)
pip install --no-deps jax==0.12.0.1 jaxlib==0.12.0.1 ml_dtypes==0.6.0 opt_einsum==3.4.0

# Run fast unit tests and C++17 kernel checks
python scripts/check.py --only core,gn
```

To import additional raw BeyondMimic ROS 2 bags locally:

```bash
python scripts/import_takes.py --archive /path/to/Dataset_beyondmimic.zip --jobs 4
```

## Usage

### Offline Benchmarks

```bash
python scripts/run.py b1_hartley_inekf b1_hartley_inmhe_gn b1_bloesch_ekf b1_bloesch_mhe_gn --jobs 4
```

### Python Online API

`OnlineEstimator` runs the GMO contact front end, the stationary startup initializer, and the configured estimator behind one causal `step()` method:

```python
from legged_estimation import OnlineEstimator, Reading

# Default per robots/g1_29dof/robot.yaml: hartley_inekf
# For sliding-window MHE on the C++17 kernel: OnlineEstimator("g1_29dof", "hartley_inmhe", solver="gn")
estimator = OnlineEstimator("g1_29dof")

# Inputs: t [s], q [rad], qd [rad/s], tau [N*m] in robot.yaml joint order;
#         acc [m/s^2] and gyro [rad/s] in IMU frame B; optional cycle index.
estimate = estimator.step(Reading(t, q, qd, tau, acc, gyro, cycle=k))  # None during startup still window
if estimate is not None:
    p_wb, v_wb, R_wb = estimate.x.p, estimate.x.v, estimate.x.R_WB
```

### Noise Covariance Calibration (`JAX`)

```bash
# Calibrate through the EKF forward-mode AD twin on Unitree B1
python scripts/train.py fit --family hartley --start trust_imu --workers 5

# Calibrate through the MHE Implicit Function Theorem twin on Unitree B1
python scripts/train.py fit-mhe --family hartley --start pretuning --workers 1

# Apply 1D velocity NEES scaling and score train and held-out splits
python scripts/train.py evaluate <fit_dir>

# Multi-take calibration across Unitree G1 OptiTrack takes
python scripts/train.py fit-takes --family hartley --workers 5
```

### C++17 and ROS 2 Jazzy Deployment

Standalone `C++17` build (`deploy/online_core/`, requires `Eigen >= 3.4`, `Pinocchio >= 3`, `yaml-cpp`):

```bash
cmake -S deploy/online_core -B build/online -DCMAKE_BUILD_TYPE=Release
cmake --build build/online -j$(nproc) && ctest --test-dir build/online --output-on-failure
```

ROS 2 Jazzy build (`deploy/ros2/`, requires `ros-jazzy-legged-model` and `ros-jazzy-legged-controllers`):

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths deploy --cmake-args -DCMAKE_BUILD_TYPE=Release
```

`C++17` `legged::online::OnlineEstimator` example:

```cpp
#include "legged/online/config.hpp"
#include "legged/online/online_estimator.hpp"

auto rcfg = legged::online::load_robot_config("robots/g1_29dof/robot.yaml");
auto ecfg = legged::online::load_estimation_config(
    "robots/g1_29dof/estimation.yaml", legged::online::ModelFamily::kHartley, "calibrated");
legged::online::EstimatorOptions opts;
opts.kind = legged::online::EstimatorKind::kHartleyInMhe;
opts.horizon = 10;
legged::online::OnlineEstimator estimator(rcfg, ecfg, opts);

if (estimator.step({t, q, qd, tau, acc, gyro, cycle}) == legged::online::StepStatus::kReady) {
  const auto& est = estimator.latest();  // p, v, R_WB, b_w, b_a, contact
}
```

See [deploy/README.md](deploy/README.md) for `controllers.yaml` configuration, `FrameBridge` kinematics, and hardware startup procedures.

## Measured Performance Summary

Evaluated on Unitree B1 (216 s, 200 Hz trot) and Unitree G1 (500 Hz BeyondMimic logs); step latencies measured on an Intel i7-14700K (`GCC 13 -O3` for `C++17`):

| Estimator | B1 Trot Vel RMSE | G1 Held-Out Skill RMSE | G1 Vel NEES | B1 MHE Solve p50 | C++17 G1 Step p50 / p99 | Steady-State Heap Allocs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hartley_inekf` | 4.05 cm/s | 22.3 cm/s | 1.6 | — | 0.022 / 0.024 ms | 0 |
| `hartley_inmhe` (`cpp/`, `p3`) | 4.05 cm/s | 22.3 cm/s | 1.6 | 0.40 ms | 0.59 / 0.88 ms | 0 |
| `bloesch_ekf` | 4.04 cm/s | 23.3 cm/s | 1.8 | — | 0.020 / 0.022 ms | 0 |
| `bloesch_mhe` (`cpp/`, `p3`) | 4.07 cm/s | 23.4 cm/s | 1.8 | 0.81 ms | 0.53 / 0.68 ms | 0 |

## Documentation

- [Documentation Home](https://denglinc.github.io/legged_estimation/)
- [Installation](https://denglinc.github.io/legged_estimation/source/getting_started/installation.html) and [System Architecture](https://denglinc.github.io/legged_estimation/source/getting_started/architecture.html)
- [Mathematical Preliminaries](https://denglinc.github.io/legged_estimation/source/foundations/mathematical_preliminaries.html) and [Contact GMO](https://denglinc.github.io/legged_estimation/source/foundations/contact_gmo.html)
- [Extended Kalman Filters](https://denglinc.github.io/legged_estimation/source/ekf/index.html) and [Moving Horizon Estimation](https://denglinc.github.io/legged_estimation/source/mhe/index.html)
- [Noise Covariance Calibration](https://denglinc.github.io/legged_estimation/source/calibration/index.html)
- [Benchmarks & Results](https://denglinc.github.io/legged_estimation/source/results/index.html)
- [C++17 & ROS 2 Deployment](https://denglinc.github.io/legged_estimation/source/deployment.html)

## License

Distributed under the [BSD-3-Clause](LICENSE) license. See [THIRD_PARTY.md](THIRD_PARTY.md) for third-party robot descriptions and dataset notices.
