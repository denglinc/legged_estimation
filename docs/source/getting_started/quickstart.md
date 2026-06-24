# Quickstart

This page provides minimal commands and API calls for Python online estimation, offline benchmark execution, `JAX` noise covariance calibration, and `C++17` / ROS 2 Jazzy deployment.

## 1. Python Online Estimator

`OnlineEstimator` runs the torque-only GMO contact front end, the stationary startup initializer, and any of the four estimators behind a single causal `step()` method:

```python
from legged_estimation import OnlineEstimator, Reading

# Default per robots/g1_29dof/robot.yaml: hartley_inekf
estimator = OnlineEstimator("g1_29dof")

# Sliding-window Hartley InMHE on the C++17 GN kernel:
estimator_mhe = OnlineEstimator("g1_29dof", estimator="hartley_inmhe", solver="gn")

# Feed sensor packets sample by sample (returns None during startup still window)
estimate = estimator.step(Reading(t, q, qd, tau, acc, gyro, cycle=k))
if estimate is not None:
    p_wb, v_wb, R_wb = estimate.x.p, estimate.x.v, estimate.x.R_WB
    b_w, b_a = estimate.x.b_w, estimate.x.b_a
```

:::{note}
During the initial `startup.still_s` (default `2.0 s`), `OnlineEstimator.step()` buffers readings, runs the GMO contact front end to measure the standing load $L$, computes accelerometer scale $s_a$, roll and pitch tilt, and initial gyroscope bias $\hat{\mathbf{b}}_{\omega,0}$, and checks startup refusal criteria. It returns `None` until the robot passes the still-window check.
:::

## 2. Offline Benchmarks

Execute entries from `configs/runs.yaml` via `scripts/run.py`:

```bash
# List available run configurations
python scripts/run.py --list 'b1_*'

# Run B1 filters and MHE (C++17 GN kernel)
python scripts/run.py b1_hartley_inekf b1_bloesch_ekf b1_hartley_inmhe_gn b1_bloesch_mhe_gn --jobs 4

# Regenerate documentation tables and figures from results/runs/
python scripts/report.py b1
```

## 3. Noise Covariance Calibration (`JAX`)

Calibrate IMU, contact-slip, and kinematic noise densities against motion capture using trust-region Levenberg–Marquardt (`scripts/train.py`):

```bash
# Calibrate through the differentiable EKF twin (forward-mode AD)
python scripts/train.py fit --family hartley --start trust_imu --workers 5

# Calibrate through the differentiable MHE twin (Implicit Function Theorem)
python scripts/train.py fit-mhe --family hartley --start pretuning --workers 1

# Apply velocity NEES covariance scaling and score train/held-out splits
python scripts/train.py evaluate <fit_result_dir>

# Multi-take calibration across Unitree G1 OptiTrack takes
python scripts/train.py fit-takes --family hartley --workers 5
```

See {doc}`../calibration/index` for the derivation and {doc}`../calibration/optimization` for CLI options.

## 4. C++17 and ROS 2 Jazzy Deployment

### 4.1 Standalone C++17 (`deploy/online_core/`)

Requires `Eigen >= 3.4`, `Pinocchio >= 3`, and `yaml-cpp` (no ROS dependencies, `0` heap allocations after initialization):

```cpp
#include "legged/online/config.hpp"
#include "legged/online/online_estimator.hpp"

auto rcfg = legged::online::load_robot_config("robots/g1_29dof/robot.yaml");
auto ecfg = legged::online::load_estimation_config(
    "robots/g1_29dof/estimation.yaml",
    legged::online::ModelFamily::kHartley,
    "calibrated");

legged::online::EstimatorOptions opts;
opts.kind = legged::online::EstimatorKind::kHartleyInMhe;
opts.horizon = 10;
legged::online::OnlineEstimator estimator(rcfg, ecfg, opts);

if (estimator.step({t, q, qd, tau, acc, gyro, cycle}) == legged::online::StepStatus::kReady) {
  const auto& est = estimator.latest();  // p, v, R_WB, b_w, b_a, contact
}
```

### 4.2 ROS 2 Jazzy (`legged_control2` plugin)

Build `deploy/` with `colcon` and configure `state_estimator` in `controllers.yaml`:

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

See {doc}`../deployment` for build commands, `FrameBridge` kinematics, and hardware startup procedures.
