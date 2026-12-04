# legged_estimation: Legged Estimation and Calibration

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2510.11539-b31b1b.svg)](https://arxiv.org/abs/2510.11539)
[![Docs](https://img.shields.io/badge/Docs-Math%20%26%20Benchmarks-0e8a6d.svg)](https://denglinc.github.io/legged_estimation/)
[![C++17 Kernel](https://img.shields.io/badge/C%2B%2B17%20GN%20Kernel-0%20Heap%20Allocs-ff7f0e.svg)](cpp/)

**End-to-end differentiable auto-calibration** and **real-time proprioceptive state estimation** for legged robots from the IMU and joint encoders/torques alone:

1. **Differentiable Auto-Calibration (JAX)** — Automatically tunes process and measurement noise covariances via trust-region Levenberg–Marquardt through differentiable **EKF** (forward-mode AD) and **MHE** (implicit differentiation at every window fixed point) twins, rescuing severely mis-tuned bad starts and beating manual tuning on unseen motion capture.
2. **Proprioceptive State Estimation (EKF → MHE)** — Unified implementations of **Bloesch OC-EKF** and **Hartley $SE_{2+m}(3)$ InEKF**, each upgrading losslessly to sliding-window **MHE** solved by a **zero-heap-allocation C++17 / Eigen Gauss-Newton kernel** (`x86-64` & `aarch64`), paired with a single load-normalized **torque-only contact front end** that transfers unchanged from quadrupeds (Unitree B1) to humanoids (Unitree G1).

> Looking for the original `arXiv:2510.11539` prototype implementations (`cuda/`, `prime/`, `matlab/`, `python/`)? See archive tag [`v1.0-paper`](https://github.com/denglinc/legged_estimation/tree/v1.0-paper).

---

### Live 3D Estimation vs Motion Capture (IMU + Joints Only)

**Unitree B1 Quadruped** — Proprioceptive `Hartley InMHE` (orange) vs Motion Capture ground truth (cyan ghost), live 3D torque-observer contact forces (green), and synchronized 4-foot gait timing:

![Unitree B1 MuJoCo Demo](docs/figures/readme/b1_mujoco_demo_readme.gif)

**Unitree G1 (29-DoF) Humanoid** — Held-out [BeyondMimic](https://beyondmimic.github.io/) spinning high-kick skill (roll excursion up to `53°`, peak speed `2.2 m/s`, `0.66°` roll RMSE) vs OptiTrack ground truth (cyan ghost), running the same calibrated estimator and torque-only contact front end:

![Unitree G1 29-DoF MuJoCo Demo](docs/figures/readme/g1_mujoco_demo_readme.gif)

---

## 1. Differentiable Auto-Calibration (JAX)

Hand-tuning 11+ coupled IMU, contact-slip, and kinematic noise variances is brittle and robot-specific. `legged_estimation.differentiable` provides exact JAX twins for both filter and MHE families, computing exact Jacobians via forward-mode AD (EKF) and the Implicit Function Theorem (MHE) under trust-region Levenberg–Marquardt.

| Model & JAX Route | Bad Start (`trust_imu`) | Rough Start (`pretuning`) | Hand-Tuned Baseline |
| --- | :---: | :---: | :---: |
| **Hartley — EKF (fwd)** | 152.6 → **4.59 cm/s** *(29 steps)* | 10.9 → **4.59 cm/s** *(17 steps)* | 4.71 cm/s |
| **Hartley — MHE (IFT)** | 152.6 → **4.59 cm/s** *(29 steps)* | 10.9 → **4.59 cm/s** *(17 steps)* | 4.71 cm/s |
| **Bloesch — EKF (fwd)** | 152.6 → **4.59 cm/s** *(40 steps)* | 10.9 → **4.60 cm/s** *(17 steps)* | 4.71 cm/s |
| **Bloesch — MHE (IFT)** | 152.6 → **4.63 cm/s** *(37 steps)* | 10.9 → **4.64 cm/s** *(18 steps)* | 4.71 cm/s |

*Held-out Unitree B1 trot velocity RMSE (`[100, 176) s`, trained on `[17.4, 100) s`). On **Unitree G1** (27 train / 15 held-out BeyondMimic mocap takes), calibrating from B1's noise lowers held-out skill velocity RMSE by **30%** for Hartley (`31.7 → 22.3 cm/s`) and **60%** for Bloesch (`58.6 → 23.3 cm/s`), bringing velocity NEES from `97 / 133` down to `1.6 / 1.8`. Full 12-run, gradient, and L-BFGS-B ablations → [Calibration Math](docs/calibration.md) · [Calibration Results](docs/results_calibration.md).*

![JAX Calibration Loss vs Iteration](docs/figures/readme/calibration_loss.png)
*Fig. 1. Levenberg–Marquardt objective $L(\theta)$ across iterations for EKF forward-mode AD and MHE implicit differentiation (IFT) from two mismatched initializations (`trust_imu` and `pretuning`).*

![Bad-Start Rescue on Unseen Held-Out Trot](docs/figures/readme/calibration_bad_start.png)
*Fig. 2. Forward velocity $v_x$ on the unseen held-out B1 trot window (`115–125 s`): severely mis-tuned `trust_imu` (`152.6 cm/s`) and rough `pretuning` (`10.9 cm/s`) vs. JAX-calibrated Hartley InEKF (`4.59 cm/s`).*

---

## 2. Proprioceptive State Estimation (EKF → MHE)

Both models share the exact same calibrated noise and torque-only contact flags, and each filter upgrades cleanly into a sliding-window MHE. On the robot, **Hartley InEKF** is the default (`OnlineEstimator("<robot>")`); **Hartley InMHE** (`C++ GN`) matches it to three digits within the real-time control budget with zero dynamic memory allocations.

| Estimator | B1 Trot Vel RMSE | G1 Held-Out Vel RMSE | Online Step p50 (B1 / G1) | C++ Heap Allocs |
| --- | :---: | :---: | :---: | :---: |
| **Hartley InEKF** *(default)* | **4.05 cm/s** | **22.3 cm/s** | 0.59 / 0.47 ms | — |
| **Hartley InMHE** *(C++ GN `p3`)* | **4.05 cm/s** | **22.3 cm/s** | **0.59 / 0.40 ms** | **0** |
| **Bloesch OC-EKF** | **4.04 cm/s** | 23.3 cm/s | **0.40 / 0.35 ms** | — |
| **Bloesch MHE** *(C++ GN `p3`)* | 4.07 cm/s | 23.4 cm/s | 0.83 / 0.53 ms | **0** |

*B1 control budget: 5.0 ms (200 Hz); G1 budget: 2.0 ms (500 Hz), single core i7-14700K including the contact front end. Full solver comparisons (`acados`, `Fatrop`, converged GN, reference GN) → [B1 Results](docs/results_b1.md) · [G1 Results](docs/results_g1.md).*

### Quadruped & Humanoid Tracking vs Motion Capture

![Unitree B1 Held-Out Trot Tracking](docs/figures/readme/b1_tracking_ekf_mhe.png)
*Fig. 3. Unitree B1 held-out dynamic trot (`115–130 s`): forward velocity $v_x$, roll, and pitch against motion capture truth across all four estimators.*

![Unitree G1 29-DoF Held-Out Dynamic Skill vs OptiTrack](docs/figures/readme/g1_tracking_optitrack.png)
*Fig. 4. Unitree G1 (29-DoF) held-out BeyondMimic dynamic skill (`g1_arma10_take2`, `7.2–11.8 s`): forward velocity $v_x$, roll (`0.66°` RMSE), and pitch (`0.64°` RMSE) against OptiTrack truth.*

### Lossless EKF → MHE Upgrade & Torque-Only Contact Front End

![Full 216 s Consistency and EKF-MHE Equivalence](docs/figures/readme/b1_ekf_vs_mhe.png)
*Fig. 5. Full 216 s B1 evaluation: (a) 2 s rolling body-velocity RMSE (shaded region marks the held-out trot split); (b) pointwise difference $\|\hat v_{\mathrm{MHE}} - \hat v_{\mathrm{EKF}}\|$ confirming `0.022 mm/s` median equivalence on $SE_{2+m}(3)$ vs. `0.66 mm/s` for Bloesch.*

![Torque-Only Contact Front End vs Motion Capture](docs/figures/readme/b1_contact_frontend.png)
*Fig. 6. Torque-only momentum observer on Unitree B1 (`119–123 s`): estimated FR stance vs. motion capture truth (top) and FR/FL normal forces with the `100 N` entry threshold (bottom).*

---

## 3. Quickstart

### Install

```bash
git lfs install --local && git lfs pull              # fetches bundled datasets/b1
mamba env create -f environment.yml && conda activate legged
pip install --no-build-isolation --no-deps -e .      # package + C++17 GN kernel (use `.` for wheel)

# Optional: JAX CPU (float64) for differentiable auto-calibration
pip install --no-deps jax==0.12.0.1 jaxlib==0.12.0.1 ml_dtypes==0.6.0 opt_einsum==3.4.0
```

### Auto-Calibrate Noise Covariances (JAX)

```bash
python scripts/train.py fit --family hartley --start trust_imu    # LM on EKF JAX twin (~1-11 min)
python scripts/train.py fit-mhe --family hartley                  # LM on MHE JAX twin via IFT
python scripts/train.py evaluate <fit_dir>                        # score train + held-out splits
```

### Quick Deploy (Python · Standalone C++17 · ROS 2 Jazzy / `legged_control2`)

**1. Python Online API** (same causal pipeline as offline benchmarks):

```python
from legged_estimation import OnlineEstimator, Reading

estimator = OnlineEstimator("g1_29dof")                           # default: hartley_inekf (or "hartley_inmhe", solver="gn")
estimate = estimator.step(Reading(t, q, qd, tau, acc, gyro, cycle=k))  # None while startup still window fills
```

**2. Standalone C++17** (`deploy/online_core/`, zero ROS deps, **0 steady-state heap allocations**, `0.02 ms` InEKF / `0.59 ms` InMHE on G1 29-DoF):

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

// Call once per 500 Hz control tick (0 heap allocations in steady state):
if (estimator.step({t, q, qd, tau, acc, gyro, cycle}) == legged::online::StepStatus::kReady) {
  const auto& est = estimator.latest();  // est.p, est.v, est.R_WB, est.b_w, est.b_a, est.contact
}
```

**3. ROS 2 Jazzy (`legged_control2` / BeyondMimic Drop-In Plugin)** — ABI-compatible with `StandbyController` & `OnnxController`, switchable in one YAML line (see [deploy/README.md](deploy/README.md)):

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths deploy --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
```

```yaml
# controllers.yaml — keep instance name `state_estimator` for `state_estimator/legged_model`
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

<details>
<summary><strong>ARM (aarch64) Zero-Allocation C++ Kernel Cross-Compile</strong></summary>

The C++ Gauss-Newton kernel builds standalone without Python or `-march=native`, exporting `liblegged_gn_core.a`, `include/legged/`, `legged_gnTargets.cmake`, and a synthetic quadruped/biped driver verified at **0 heap allocations** via `LD_PRELOAD`:

```bash
mamba create -n legged-aarch64 -c conda-forge gxx_linux-aarch64 eigen=5.0.1 cmake make
conda activate legged-aarch64
cmake -S . -B build/arm -DLEGGED_BUILD_PYTHON=OFF -DLEGGED_NATIVE_ARCH=OFF \
      -DCMAKE_C_COMPILER=aarch64-conda-linux-gnu-gcc \
      -DCMAKE_CXX_COMPILER=aarch64-conda-linux-gnu-g++
cmake --build build/arm && cmake --install build/arm --prefix <prefix>
```

</details>

<details>
<summary><strong>Reproducing Benchmarks, Importing BeyondMimic G1 Logs & Running Tests</strong></summary>

The Unitree B1 hardware log (`datasets/b1`) is bundled via Git LFS. BeyondMimic G1 ROS 2 bags are **not redistributed**; import them locally with `scripts/import_takes.py`:

```bash
# Import local BeyondMimic archive (in a small ROS-bag helper venv)
python -m venv --system-site-packages build/bagenv
build/bagenv/bin/python -m pip install -r scripts/bag_requirements.txt
build/bagenv/bin/python scripts/import_takes.py --archive <path/to/Dataset_beyondmimic.zip>

# Run benchmark matrix and regenerate report pages
python scripts/run.py b1_hartley_inekf b1_hartley_inmhe_gn --jobs 4
python scripts/report.py b1

# Full test suite (auto-skips optional assets/solvers when absent), lint, and static docs
python scripts/check.py [--slow]
ruff check src tests scripts
bash site/build.sh _site
```

</details>

<details>
<summary><strong>Repository Layout & Sensor Conventions</strong></summary>

- `src/legged_estimation/`: `lie/`, `models/`, `problems/`, `inference/` (C++ GN, Fatrop, acados, ref GN), `estimators/`, `differentiable/` (JAX EKF & MHE IFT twins), `data/` (contact front end & loaders), `online.py`, `pipeline.py`.
- `cpp/`: header-only closed-form Jacobians + zero-allocation Eigen GN solver (`liblegged_gn_core.a`) & nanobind module.
- `deploy/`: standalone C++17 online library (`online_core/`) and ROS 2 Jazzy `legged_control2` packages (`ros2/legged_estimation_{adapters,controllers}/`).
- `robots/{b1,g1_29dof}/`: URDF/MJCF descriptions (`robot.yaml`) and calibrated noise (`estimation.yaml`).
- `datasets/b1/`: bundled B1 hardware Zarr store + `SOURCE.md` + `MANIFEST.sha256`.
- `configs/`: estimator stopping policies, run matrix (`runs.yaml`), G1 take splits (`g1_takes.yaml`).
- **Sensor conventions**: IMU frame `B` includes calibrated mounting (`imu.mounting_rpy_rad`); specific force is scaled to $g$ over the startup still window; repeated encoder packets skip stance updates; dropped controller cycles are handled by cycle counters without interpolating IMU samples.

</details>

---

## 4. Documentation, Citation & License

- **Mathematical Derivations**: [Contact-Aided EKF](docs/contact_aided_ekf.md) · [Contact-Aided MHE](docs/contact_aided_mhe.md) · [Torque-Only Contact](docs/contact.md) · [Window Solvers](docs/solvers.md) · [JAX Calibration](docs/calibration.md)
- **Full Benchmarks**: [Unitree B1](docs/results_b1.md) · [Unitree G1](docs/results_g1.md) · [Calibration Ablations](docs/results_calibration.md) · [Rendered Site](https://denglinc.github.io/legged_estimation/)

If you find this work useful in your research, please cite:

```bibtex
@article{cheng2025legged_estimation,
  title   = {Simultaneous Calibration of Noise Covariance and Kinematics for State Estimation of Legged Robots via Bi-level Optimization},
  author  = {Cheng, Denglin and Kang, Jiarong and Xiong, Xiaobin},
  journal = {arXiv preprint arXiv:2510.11539},
  year    = {2025}
}
```

Released under the [BSD-3-Clause](LICENSE) license. See [THIRD_PARTY.md](THIRD_PARTY.md) and `datasets/b1/SOURCE.md` for bundled robot description notices and benchmark acknowledgements.
