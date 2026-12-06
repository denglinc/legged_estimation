# legged_estimation: Legged Estimation and Calibration

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2510.11539-b31b1b.svg)](https://arxiv.org/abs/2510.11539)
[![Docs](https://img.shields.io/badge/Docs-Math%20%26%20Benchmarks-0e8a6d.svg)](https://denglinc.github.io/legged_estimation/)
[![C++17 Kernel](https://img.shields.io/badge/C%2B%2B17%20GN%20Kernel-0%20Heap%20Allocs-ff7f0e.svg)](cpp/)

Real-time proprioceptive state estimation (**EKF & MHE**) and **JAX differentiable noise calibration** for legged robots — using only the IMU and joint encoders/torques.

| Unitree B1 (Quadruped) | Unitree G1 (29-DoF Humanoid) |
| :---: | :---: |
| ![Unitree B1 Demo](docs/figures/readme/b1_mujoco_demo_readme.gif) | ![Unitree G1 Demo](docs/figures/readme/g1_mujoco_demo_readme.gif) |

*`Hartley InMHE` estimate (**orange**) vs. motion-capture truth (**cyan**), with ground trajectories and torque-only stance forces (**green**).*

- **Differentiable Auto-Calibration (JAX)** — Automatically tunes IMU, contact-slip, and kinematic noise covariances via trust-region Levenberg–Marquardt through differentiable EKF and MHE twins.
- **Unified EKF → MHE Estimation** — Supports **Bloesch OC-EKF** and **Hartley $SE_{2+m}(3)$ InEKF**, each upgrading to sliding-window MHE via a zero-heap-allocation C++17 Gauss–Newton kernel (`< 0.6 ms/step` at 500 Hz) with a torque-only contact front end.
- **Ready to Deploy** — Run directly in Python, standalone C++17 (`deploy/online_core/`), or as a drop-in ROS 2 Jazzy `legged_control2` plugin (`deploy/ros2/`).

> Looking for the original `arXiv:2510.11539` prototype implementations? See archive tag [`v1.0-paper`](https://github.com/denglinc/legged_estimation/tree/v1.0-paper).

---

## Install

```bash
git lfs install --local && git lfs pull            # bundled Unitree B1 dataset
mamba env create -f environment.yml && conda activate legged
pip install --no-build-isolation --no-deps -e .    # Python package + C++17 GN kernel

# Optional: JAX CPU (float64) for auto-calibration
pip install --no-deps jax==0.12.0.1 jaxlib==0.12.0.1 ml_dtypes==0.6.0 opt_einsum==3.4.0
```

---

## Quickstart

### 1. Python Online API

```python
from legged_estimation import OnlineEstimator, Reading

estimator = OnlineEstimator("g1_29dof")  # default: hartley_inekf (or "hartley_inmhe", solver="gn")
estimate = estimator.step(Reading(t, q, qd, tau, acc, gyro, cycle=k))  # None during startup still window
```

### 2. Auto-Calibrate Noise Covariances (JAX)

```bash
python scripts/train.py fit --family hartley --start trust_imu   # calibrate via EKF twin
python scripts/train.py fit-mhe --family hartley                 # calibrate via MHE twin (IFT)
python scripts/train.py evaluate <fit_dir>                       # score train & held-out splits
```

### 3. Deploy (Standalone C++17 or ROS 2 `legged_control2`)

**Standalone C++17** (`deploy/online_core/`, zero ROS dependencies, 0 steady-state heap allocations):

```bash
cmake -S deploy/online_core -B build/online -DCMAKE_BUILD_TYPE=Release
cmake --build build/online -j$(nproc) && ctest --test-dir build/online --output-on-failure
```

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

**ROS 2 Jazzy (`legged_control2` drop-in plugin)** — full launch and parameter reference in [deploy/README.md](deploy/README.md):

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths deploy --cmake-args -DCMAKE_BUILD_TYPE=Release
```

```yaml
# controllers.yaml
controller_manager:
  ros__parameters:
    update_rate: 500
    state_estimator:
      type: legged_estimation_controllers/StateEstimator

state_estimator:
  ros__parameters:
    model: {base_name: "pelvis", six_dof_contact_names: ["LL_FOOT", "LR_FOOT"]}
    estimator:
      type: "hartley_inmhe"   # hartley_inmhe | hartley_inekf | bloesch_mhe | bloesch_ekf | lkf
      robot_config: "/path/to/legged_estimation/robots/g1_29dof/robot.yaml"
      estimation_config: "/path/to/legged_estimation/robots/g1_29dof/estimation.yaml"
      policies_config: "/path/to/legged_estimation/configs/estimators/policies.yaml"
      policy_name: "p3"
```

---

## Benchmarks

Held-out evaluation on **Unitree B1** (200 Hz trot) and **Unitree G1** (500 Hz [BeyondMimic](https://beyondmimic.github.io/) dynamic skills). Full ablations, solver comparisons, and derivations are available on the [documentation site](https://denglinc.github.io/legged_estimation/).

| Estimator | B1 Vel RMSE | G1 Vel RMSE | Step Time p50 (B1 / G1) | C++ Heap Allocs |
| --- | :---: | :---: | :---: | :---: |
| **Hartley InEKF** *(default)* | **4.05 cm/s** | **22.3 cm/s** | 0.59 / 0.47 ms | — |
| **Hartley InMHE** *(C++ GN)* | **4.05 cm/s** | **22.3 cm/s** | **0.59 / 0.40 ms** | **0** |
| **Bloesch OC-EKF** | **4.04 cm/s** | 23.3 cm/s | **0.40 / 0.35 ms** | — |
| **Bloesch MHE** *(C++ GN)* | 4.07 cm/s | 23.4 cm/s | 0.83 / 0.53 ms | **0** |

*Auto-calibration rescues a severely mis-tuned start on B1 from `152.6 → 4.59 cm/s` (beating the `4.71 cm/s` hand-tuned baseline) and lowers held-out G1 skill velocity error by 30%–60%.*

![Bad-Start Rescue on Unseen Held-Out Trot](docs/figures/readme/calibration_bad_start.png)

![Unitree B1 Held-Out Trot Tracking](docs/figures/readme/b1_tracking_ekf_mhe.png)

![Unitree G1 29-DoF Held-Out Dynamic Skill vs OptiTrack](docs/figures/readme/g1_tracking_optitrack.png)

<details>
<summary><strong>More Figures: Calibration Convergence, EKF–MHE Equivalence &amp; Contact Observer</strong></summary>

<br>

![JAX Calibration Loss vs Iteration](docs/figures/readme/calibration_loss.png)

![Full 216 s Consistency and EKF-MHE Equivalence](docs/figures/readme/b1_ekf_vs_mhe.png)

![Torque-Only Contact Front End vs Motion Capture](docs/figures/readme/b1_contact_frontend.png)

</details>

---

## Documentation, Citation & License

- **Documentation**: [Docs Home](https://denglinc.github.io/legged_estimation/) · [Contact GMO](https://denglinc.github.io/legged_estimation/source/foundations/contact_gmo.html) · [EKF](https://denglinc.github.io/legged_estimation/source/ekf/index.html) · [MHE & Solvers](https://denglinc.github.io/legged_estimation/source/mhe/index.html) · [Calibration](https://denglinc.github.io/legged_estimation/source/calibration/index.html) · [Results (B1 & G1)](https://denglinc.github.io/legged_estimation/source/results/index.html) · [Deploy Guide](https://denglinc.github.io/legged_estimation/source/deployment.html)

```bibtex
@inproceedings{cheng2026legged_bilevel_calibration,
  title         = {Simultaneous Calibration of Noise Covariance and Kinematics for State Estimation of Legged Robots via Bi-level Optimization},
  author        = {Denglin Cheng and Jiarong Kang and Xiaobin Xiong},
  booktitle     = {Proceedings of the IEEE International Conference on Robotics and Automation (ICRA)},
  year          = {2026},
  pages         = {2441--2448},
  doi           = {10.1109/ICRA57385.2026.11697412},
  eprint        = {2510.11539},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
```

Released under the [BSD-3-Clause](LICENSE) license. See [THIRD_PARTY.md](THIRD_PARTY.md) for bundled robot descriptions and benchmark acknowledgements.
