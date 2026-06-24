# System Architecture

`legged_estimation` separates Lie-group primitives, process and measurement models, factor-graph linear algebra, solver backends, estimators, `JAX` calibration twins, and `C++17` / ROS 2 deployment into distinct module layers checked by `tests/test_architecture.py`.

## Estimation Pipeline Overview

All four estimators consume the same causal sensor stream and GMO contact front-end outputs:

```text
  IMU (acc, gyro) + Joint Encoders (q, qd) + Joint Torques (tau)
                             │
                             ▼
        ┌────────────────────────────────────────────┐
        │   Startup Still Window & Preprocessing     │  acc scale s_a, initial roll/pitch,
        │   (data/preprocessing.py / StillInit C++)  │  initial gyro bias b_w0, stale mask
        └────────────────────┬───────────────────────┘
                             │
                             ▼
        ┌────────────────────────────────────────────┐
        │    Torque-Only Contact Front End (GMO)     │  Generalized Momentum Observer (Pinocchio)
        │    (data/frontend.py / TorqueFrontend C++) │  → normal force n_i, flags C_i, prob p_i,
        └────────────────────┬───────────────────────┘    slip scale s_{i,k} = 1 / (min p + ε)
                             │
             ┌───────────────┴───────────────┐
             ▼                               ▼
   ┌─────────────────────┐         ┌──────────────────────┐
   │  Single-Step Filter │         │ Sliding-Window MHE   │
   │  • Bloesch OC-EKF   │  N = 0  │ • Bloesch MHE        │
   │  • Hartley InEKF    │ ◄─────► │ • Hartley InMHE      │
   └─────────────────────┘  exact  └──────────┬───────────┘
                                              │
                     ┌────────────────────────┼────────────────────────┐
                     ▼                        ▼                        ▼
             C++17 GN Kernel          Reference GN (NumPy)      Fatrop / acados
             (0 heap allocs)          (Chain QR benchmark)      (Form B OCP / SQP)
```

For offline noise covariance calibration, `src/legged_estimation/differentiable/` implements `float64` `JAX` twins of both EKF filters (forward-mode AD) and both sliding-window MHEs (Implicit Function Theorem) and optimizes log-variances against motion-capture velocity and tilt residuals.

## Module Layer Hierarchy

Within `src/legged_estimation/`, imports point downward along the dependency graph:

```text
  evaluation / pipeline / online          (experiment orchestration, scoring, live loop)
           │
           ├──► estimators                (bloesch_ekf, hartley_inekf, bloesch_mhe, hartley_inmhe, moving_horizon)
           │         │
           │         ├──► inference       (kalman, gn, reference_gn, policies, native C++ _gn, fatrop, acados)
           │         │         │
           │         │         └──► problems  (bloesch/hartley factors, arrival cost, chain QR elimination, whitening)
           │         │                   │
           │         └───────────────────┴──► models  (sensors, bloesch/{state,process,measurement}, hartley/...)
           │                                     │
           │                                     └──► lie  (so3, sek3, symbolic Lie algebra for CasADi)
           │
           ├──► differentiable            (JAX float64 twins: EKF, MHE, IFT, trust-region LM, multi-take vmap)
           └──► robot / data / simulation (Pinocchio URDF kinematics & dynamics, GMO front end, dataset adapters)
```

### Enforced Repository Invariants

1. **Robot-independent core**: Neither the five core layers (`lie`, `models`, `problems`, `inference`, `estimators`) nor `differentiable`, `robot`, `pipeline`, or `evaluation/metrics.py` contain robot names, joint names, or link names. Robot parameters reside in `robots/<robot>/robot.yaml` and `robots/<robot>/estimation.yaml`.
2. **No file I/O in core layers**: Core estimation modules operate on in-memory arrays and dataclasses (excluding `inference/native` build-cache paths).
3. **Analytical Jacobians only**: No finite differences are used inside estimators or calibration solvers; every analytical derivative is tested against `CasADi`/`Pinocchio` symbolic differentiation or Lie-group identities. Finite differences appear only inside `tests/differentiable/` as an external check on `JAX` AD and IFT derivatives.
4. **One native OCP solver per OS process**: Because `acados` bundles its own `libblasfeo` while `CasADi`'s `Fatrop` plugin links the `conda-forge` `libblasfeo`, `scripts/check.py` and `scripts/run.py` run native backends in separate subprocesses.
5. **Shared YAML configuration in deployment**: `deploy/online_core/` parses `robots/<robot>/robot.yaml`, `robots/<robot>/estimation.yaml`, and `configs/estimators/policies.yaml` directly without duplicating parameter tables in `C++` or ROS 2 files.

## Repository Layout

| Directory | Role |
| :--- | :--- |
| `src/legged_estimation/` | Core Python library (`lie`, `models`, `problems`, `inference`, `estimators`, `differentiable`) |
| `cpp/` | `Eigen`-only `C++17` MHE Gauss–Newton kernel (`legged_gn`, `0` heap allocations) and `nanobind` bindings |
| `deploy/online_core/` | Standalone `C++17` online estimation library (GMO front end, `StillInitializer`, EKF/MHE; no ROS) |
| `deploy/ros2/` | ROS 2 Jazzy `legged_control2` `ChainableControllerInterface` plugin and `FrameBridge` adapter |
| `robots/` | Robot URDFs, contact points, IMU timing/mounting, GMO armature, and calibrated noise YAML files |
| `configs/` | Estimator configs, stopping policies (`policies.yaml`), benchmark run matrix (`runs.yaml`), G1 take splits |
| `datasets/` | Unitree B1 dataset (`datasets/b1/`) and 33 BeyondMimic Unitree G1 OptiTrack takes (`datasets/g1/`) via Git LFS |
| `scripts/` | CLI scripts: `run.py`, `train.py`, `frontend.py`, `report.py`, `check.py`, `import_takes.py`, `import_bag.py` |
| `docs/` | Sphinx documentation source |

## Adding a Robot

Adding a quadruped or humanoid requires YAML and URDF files under `robots/<name>/` without modifying core Python or `C++` modules:

1. **Create `robots/<name>/robot.yaml`**: Define the URDF path and SHA-256 hash, `imu_frame` (rigidly attached to the root body for the InEKF and GMO), sensor-order `joint_names`, `contacts` (frame and optional offset), IMU `lag_s` and `hold` rule, GMO `armature_kgm2`, `clock.dt_s`, and `startup.still_s`.
2. **Identify rotor armature** (if absent from the URDF): Run `python scripts/frontend.py armature --dataset <dataset>` to fit reflected rotor inertia per kinematic chain depth over swing intervals without motion capture (see {doc}`../foundations/contact_gmo`).
3. **Create `robots/<name>/estimation.yaml`**: Populate initial noise densities from `robots/b1/estimation.yaml` (or calibrate via `python scripts/train.py fit` / `fit-takes` when motion-capture ground truth is available) and define the diagonal initial state covariance `prior`.
4. **Instantiate**: Call `OnlineEstimator("<name>")` in Python or pass the new YAML paths to `deploy/online_core/` or `controllers.yaml`.
