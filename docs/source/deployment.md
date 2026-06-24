# C++17 & ROS 2 Jazzy Deployment

`deploy/` contains the standalone `C++17` online estimation library (`deploy/online_core/`) and the ROS 2 Jazzy `ros2_control` packages (`deploy/ros2/`) for `legged_control2` and BeyondMimic `motion_tracking_controller`, isolated from the Python library (`src/legged_estimation/`) and the `Eigen`-only Gauss–Newton MHE kernel (`cpp/`).

---

## 1. Deployment Architecture

```text
deploy/
├── online_core/                         # Standalone C++17 online library (no ROS dependencies)
│   ├── include/legged/online/           #   config, contact_kinematics, torque_frontend (GMO),
│   │                                    #   still_initializer, hartley_inekf, bloesch_ekf,
│   │                                    #   online_estimator
│   ├── src/
│   └── tests/                           #   export_reference.py + test_online_core (0-alloc + parity)
└── ros2/
    ├── legged_estimation_adapters/      # C++17 ament package without rclcpp
    │                                    #   StateEstimatorBase, FrameBridge, LkfAdapter,
    │                                    #   LeggedEstimatorAdapter
    └── legged_estimation_controllers/   # ROS 2 Jazzy ChainableControllerInterface plugin
        ├── legged_estimation_controllers.xml
        ├── config/{g1,b1}/controllers.yaml
        ├── include/ & src/              #   StateEstimatorController (pluginlib, -fno-fast-math)
        └── tests/test_plugin_harness.cpp
```

### Supported Estimators & `C++17` Latencies

All five estimators run behind the `legged_estimation_controllers/StateEstimator` plugin and are selected via `state_estimator.ros__parameters.estimator.type`:

| `estimator.type` | Backend | Model | G1 29-DoF Step Time (p50 / p99, GCC 13 `-O3`) | Steady-State Heap Allocs |
| :--- | :--- | :--- | :---: | :---: |
| `hartley_inmhe` | `legged::hartley::Kernel` (`cpp/`) | Contact-aided Right-Invariant MHE ($N = 10$) | `0.59 ms / 0.88 ms` | `0` |
| `bloesch_mhe` | `legged::bloesch::Kernel` (`cpp/`) | Observability-constrained Bloesch MHE ($N = 10$) | `0.53 ms / 0.68 ms` | `0` |
| `hartley_inekf` | `legged::online::HartleyInEkf` | Contact-aided Right-Invariant EKF | `0.022 ms / 0.024 ms` | `0` |
| `bloesch_ekf` | `legged::online::BloeschEkf` | Observability-constrained Bloesch EKF | `0.020 ms / 0.022 ms` | `0` |
| `lkf` | `LkfAdapter` | `legged_control2` v3.6 GMO + Linear Kalman Filter | — | — |

### Design Invariants

1. **Shared YAML configuration**: `legged_online_core` loads `robots/<robot>/robot.yaml`, `robots/<robot>/estimation.yaml`, and `configs/estimators/policies.yaml` directly without duplicating noise or armature tables in ROS config files.
2. **`0` heap allocations after initialization**: Verified over `5,000` ticks on Unitree B1 (12-DoF, 4 contacts) and Unitree G1 (29-DoF, 2 contacts) under `LD_PRELOAD=liblegged_malloc_count.so`.
3. **IMU-to-root `FrameBridge`**: Internal estimation runs in IMU frame $\mathcal B$ (`imu_in_pelvis` plus optional `mounting_rpy_rad`). `FrameBridge` maps pose and local twist back to `LeggedModel`'s root frame $\mathcal P$ (`pelvis` or `trunk`) with lever-arm velocity compensation:

   $$
   \mathbf v_{\mathcal P} = \mathbf R_{\mathcal P\mathcal B}\,\mathbf R_{\mathcal W\mathcal B}^\top \mathbf v_{\mathcal W\mathcal B} - \boldsymbol\omega_{\mathcal P} \times \mathbf p_{\mathcal P\mathcal B},
   $$

   and records a one-time ground height offset $p_{\mathrm{ground}}$ at the end of the still window so the base starts relative to $z = 0$ in RViz and `StandbyController`.
4. **ABI and `LeggedModel` isolation**: Links against `ros-jazzy-legged-model` without mutating its shared `pinocchio::Model` (rebasing, armature, and toe contact offsets remain private inside `legged_online_core`), exports `legged_estimation_controllers/StateEstimator`, and does not shadow `liblegged_estimation.so`.
5. **`-fno-fast-math` compilation guard**: `legged_control2` passes a 64-bit `LeggedModel::SharedPtr*` through `hardware_interface::StateInterface`'s `double` slot (subnormal IEEE-754 exponent). `legged_estimation_controllers` enforces `-fno-fast-math` in CMake and fails compilation if `__FAST_MATH__` is defined.

---

## 2. Build & Verification

### 2.1 Standalone `C++17` (`deploy/online_core/`)

Requires `Eigen >= 3.4`, `Pinocchio >= 3`, and `yaml-cpp`:

```bash
cmake -S deploy/online_core -B /tmp/legged_online_build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/legged_online_build -j$(nproc)
ctest --test-dir /tmp/legged_online_build --output-on-failure

# 5,000-step heap-allocation and step-time verification
LD_PRELOAD=/tmp/legged_online_build/liblegged_malloc_count.so \
  /tmp/legged_online_build/test_online_core \
    --repo-root "$(pwd)" --bench-steps 5000 --require-zero-alloc
```

Differential numerical parity test against Python `OnlineEstimator`:

```bash
python deploy/online_core/tests/export_reference.py --dataset b1 --steps 4200 --out /tmp/ref_b1.bin
LD_PRELOAD=/tmp/legged_online_build/liblegged_malloc_count.so \
  /tmp/legged_online_build/test_online_core \
    --repo-root "$(pwd)" --trace /tmp/ref_b1.bin --bench-steps 0 --require-zero-alloc
```

### 2.2 ROS 2 Jazzy (`colcon`)

In a ROS 2 Jazzy workspace containing `ros-jazzy-legged-model` and `ros-jazzy-legged-controllers`:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths deploy \
  --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
source install/setup.bash
colcon test --base-paths deploy --event-handlers console_direct+
colcon test-result --all --verbose
```

:::{note}
When cross-compiling for `aarch64` onboard computers (Unitree G1 or Jetson Orin), keep `-DLEGGED_NATIVE_ARCH=OFF` (the default in `deploy/online_core`) so `-march=native` is omitted.
:::

---

## 3. ROS 2 `legged_control2` / BeyondMimic Integration

1. Source the workspace overlay (`source install/setup.bash`) on top of `/opt/ros/jazzy/setup.bash`.
2. Configure `controllers.yaml` (see templates in `deploy/ros2/legged_estimation_controllers/config/{g1,b1}/controllers.yaml`):
   - Keep the controller instance name as `state_estimator` (downstream `StandbyController`, `OnnxController`, and `MotionTrackingController` claim `state_estimator/legged_model`).
   - Set `state_estimator.type: legged_estimation_controllers/StateEstimator`.
   - Point `estimator.robot_config`, `estimator.estimation_config`, and `estimator.policies_config` to the paths under `robots/<robot>/` and `configs/estimators/policies.yaml`.

### ROS 2 Interfaces

| Interface | Type | Description |
| :--- | :--- | :--- |
| `state_estimator/legged_model` | `StateInterface` (`double`) | Exported `LeggedModel::SharedPtr*` for downstream controllers |
| `/tf` | `tf2_msgs/msg/TFMessage` | `odom -> <base_name>` transform |
| `/joint_states` | `sensor_msgs/msg/JointState` | Joint positions, velocities, efforts |
| `~/odom` | `nav_msgs/msg/Odometry` | Root pose and local twist |
| `~/contact_wrenches/<contact>` | `geometry_msgs/msg/WrenchStamped` | Estimated world-frame contact wrench per foot |
| `~/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | Ready/buffering/refused status, biases, solver iterations, step ms, contact probabilities |
| `~/reset_estimator` | `std_srvs/srv/Trigger` | Atomic reset back into the startup still window |

---

## 4. Hardware & MuJoCo Startup Procedure

1. **On the hoist (feet unloaded)**: `StandbyController` can activate while `state_estimator` is buffering or refusing start due to unloaded feet; `FrameBridge` populates `LeggedModel` with a kinematic standby pose ($z$ from forward kinematics, $\mathbf v = \mathbf 0$).
2. **On flat ground**: Lower the robot into double or quadruple support and hold stationary for `startup.still_s` (default `2.0 s`).
3. **Manual reset**: If the robot moved during the initial window, wait for the automatic retry window or call:
   ```bash
   ros2 service call /state_estimator/reset_estimator std_srvs/srv/Trigger {}
   ```
4. **Controller transition**: Verify `~/diagnostics` reports `ready: true` (`level: OK`) before switching from `standby_controller` to `walking_controller` or `motion_tracking_controller`.
