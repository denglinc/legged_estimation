# G1 estimator data

Unitree G1 29-DoF humanoid hardware recordings for developing, calibrating, and evaluating proprioceptive state
estimators, converted from the publicly released **[BeyondMimic](https://beyondmimic.github.io/)** dataset
(*BeyondMimic: From Motion Tracking to Versatile Humanoid Control via Guided Diffusion*, Liao et al., `arXiv:2508.08241`)
and packaged one trajectory per subdirectory in the same Zarr v2 + CSV + URDF/MJCF layout as `datasets/b1/`.

Each trajectory directory contains:

- **Onboard sensors** (`sensor`): 500 Hz pelvis IMU (`imu_acc_b`, `imu_gyro_b`), 29 joint encoders, joint velocities,
  motor torques, and 2 foot normal-wrench channels.
- **Ground truth** (`state`): 500 Hz base pose and linear/angular velocities, foot frame positions and velocities, toe
  contact point positions and velocities, and binary stance labels derived from aligned OptiTrack motion capture and
  URDF forward kinematics.

Recording facts:

- **33 non-fallen OptiTrack trajectories** (`20` training takes, `13` held-out takes across the BeyondMimic hardware
  ablation bags in `configs/g1_takes.yaml`), sampled uniformly at `500 Hz` (`dt = 0.002 s`).
- Every take begins with a stationary standing interval (`still_window_s`, used for causal startup initialization)
  followed by a dynamic whole-body motion-tracking skill (`skill`).
- Every trajectory is stored twice: as a compressed Zarr format 2 store (`<take>.zarr/`) and as two lossless CSV tables
  (`csv/sensor.csv`, `csv/state.csv`), accompanied by the 29-DoF Unitree G1 URDF, meshes, MuJoCo MJCF, `dataset.yaml`,
  `SOURCE.md`, and `MANIFEST.sha256`.

## Files

```text
datasets/g1/
├── README.md                    overview, schema, conventions, and 33-trajectory index (this file)
├── SOURCE.md                    BeyondMimic archive provenance and manifest verification
└── g1_<bag>_take<i>/            one directory per trajectory (33 non-fallen OptiTrack takes)
    ├── README.md                per-take duration, height bounds, and layout summary
    ├── SOURCE.md                source bag, Motive CSV take, clock offset, and alignment metrics
    ├── dataset.yaml             estimator config (robot, IMU mounting, still_window_s, timeline_s)
    ├── MANIFEST.sha256          sha256 of every file in the take (sha256sum --strict -c MANIFEST.sha256)
    ├── g1_<bag>_take<i>.zarr/   Zarr format 2 store: data/sensor/*, data/state/*, data/time, meta/episode_ends
    ├── csv/
    │   ├── sensor.csv           t + all onboard sensor columns, with header row
    │   └── state.csv            t + all OptiTrack ground-truth columns, with header row
    └── robot/
        ├── LICENSE              BSD-3-Clause license of the Unitree G1 model files
        ├── urdf/g1/main.urdf    Unitree G1 29-DoF URDF
        ├── meshes/              STL link meshes
        └── mjcf/                MuJoCo scene.xml and g1_29dof.xml
```

## Quick start

Python, with `zarr` and `numpy`:

```python
import zarr

root = zarr.open_group("datasets/g1/g1_arma0_take1/g1_arma0_take1.zarr", mode="r")
sensor = {k: v[:] for k, v in root["data/sensor"].arrays()}   # imu_acc_b, imu_gyro_b, joint_pos, ...
state = {k: v[:] for k, v in root["data/state"].arrays()}     # base_pos_w, base_quat_wxyz, ...
t = root["data/time"][:]
print(root.attrs["leg_order"], len(root.attrs["joint_names"]))  # ['left_foot', 'right_foot'] 29
```

CSV, with `pandas`:

```python
import pandas as pd

sensor = pd.read_csv("datasets/g1/g1_arma0_take1/csv/sensor.csv")
state = pd.read_csv("datasets/g1/g1_arma0_take1/csv/state.csv")
```

Through `legged_estimation`:

```python
from legged_estimation.pipeline import load_recording

recording = load_recording("g1_arma0_take1")
```

## Contents

### Sensors (`data/sensor/`, CSV `sensor.csv`)

| Array | Shape | Columns | Units | Content |
| :--- | :--- | :--- | :--- | :--- |
| `imu_acc_b` | `(T, 3)` | `x, y, z` | m/s² | accelerometer specific force in calibrated pelvis IMU frame `B` |
| `imu_gyro_b` | `(T, 3)` | `x, y, z` | rad/s | gyroscope angular rate in `B` |
| `joint_pos` | `(T, 29)` | `left_hip_pitch_joint, ..., right_wrist_yaw_joint` | rad | joint encoder positions |
| `joint_vel` | `(T, 29)` | same | rad/s | onboard joint velocities |
| `joint_tau` | `(T, 29)` | same | N·m | motor torque measurements |
| `foot_force` | `(T, 2)` | `left_foot, right_foot` | N | onboard foot normal wrench channel (`LL_FOOT`, `LR_FOOT`; diagnostic only, unused by estimators) |

### Ground truth (`data/state/`, CSV `state.csv`)

| Array | Shape | Columns | Units | Content |
| :--- | :--- | :--- | :--- | :--- |
| `base_pos_w` | `(T, 3)` | `x, y, z` | m | calibrated IMU origin position in world frame `W` |
| `base_quat_wxyz` | `(T, 4)` | `w, x, y, z` | 1 | unit quaternion rotating `B` vectors into `W` |
| `base_linvel_w` | `(T, 3)` | `x, y, z` | m/s | base linear velocity in `W` (21-sample zero-lag cubic FIR derivative) |
| `base_linvel_b` | `(T, 3)` | `x, y, z` | m/s | base linear velocity in `B` |
| `base_angvel_b` | `(T, 3)` | `x, y, z` | rad/s | base angular velocity in `B` |
| `foot_pos_w` | `(T, 6)` | `left_foot_{x,y,z}, right_foot_{x,y,z}` | m | URDF sole frames (`LL_FOOT`, `LR_FOOT`) in `W` |
| `foot_vel_w` | `(T, 6)` | same | m/s | velocity of `foot_pos_w` |
| `foot_contact_pos_w` | `(T, 6)` | same | m | toe contact points (`+80 mm` along sole `x` from `LL_FOOT`/`LR_FOOT`) in `W` |
| `foot_contact_vel_w` | `(T, 6)` | same | m/s | velocity of `foot_contact_pos_w` |
| `contact` | `(T, 2)` | `left_foot, right_foot` | bool | kinematic ground-truth stance labels |

## Conventions

- **World frame (`W`)**: `z` up, aligned with gravity, floor at `z = 0`.
- **Base / IMU frame (`B`)**: URDF `imu_in_pelvis` rotated by the unit's measured static mounting offset
  `mounting_rpy_rad = [-0.0228585694737, 0.0267719215062, -0.000923111872717]` rad (`2.02°`, recorded in each take's
  `dataset.yaml`).
- **Quaternion**: `w, x, y, z` (body to world), sign-continuous across time.
- **Joints (29-DoF)**: 6 left-leg joints, 6 right-leg joints, 3 waist joints (`yaw, roll, pitch`), 7 left-arm joints,
  and 7 right-arm joints (`robots/g1_29dof/robot.yaml`). Evaluating through `g1_23dof` selects the 23 non-wrist columns
  by joint name.
- **Units**: SI throughout (`m`, `s`, `rad`, `N·m`).

## Included Trajectories (33 Non-Fallen OptiTrack Takes)

| Trajectory | Split | Steps `T` | Duration (s) | Still Window (s) | Dynamic Skill (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `g1_arma0_take1` | training | 13307 | 26.614 | `0.5–19.8` | `19.8–26.6` |
| `g1_arma0_take2` | training | 5615 | 11.230 | `0.5–4.4` | `4.4–11.2` |
| `g1_arma0_take3` | training | 5748 | 11.496 | `0.5–3.9` | `3.9–11.4` |
| `g1_arma0p1_take1` | training | 5815 | 11.630 | `0.5–5.3` | `5.3–11.6` |
| `g1_arma0p1_take2` | training | 4852 | 9.704 | `0.5–3.3` | `3.3–9.7` |
| `g1_arma0p1_take3` | training | 4502 | 9.004 | `0.5–3.2` | `3.2–9.0` |
| `g1_arma10_take1` | held out | 3364 | 6.728 | `0.5–1.9` | `1.9–6.7` |
| `g1_arma10_take2` | held out | 7306 | 14.612 | `0.5–7.4` | `7.4–14.6` |
| `g1_arma10_take3` | held out | 4065 | 8.130 | `0.5–1.5` | `1.5–8.1` |
| `g1_asap_take1` | training | 6073 | 12.146 | `0.5–5.4` | `5.4–12.1` |
| `g1_asap_take2` | training | 4652 | 9.304 | `0.5–3.2` | `3.2–9.3` |
| `g1_asap_take3` | training | 3902 | 7.804 | `0.5–2.5` | `2.5–7.8` |
| `g1_axisangle_take1` | training | 4473 | 8.946 | `0.5–2.5` | `2.5–8.9` |
| `g1_axisangle_take3` | training | 4619 | 9.238 | `0.5–3.0` | `3.0–9.2` |
| `g1_delay2_take1` | training | 5302 | 10.604 | `0.5–4.0` | `4.0–10.6` |
| `g1_delay2_take2` | training | 4578 | 9.156 | `0.5–2.7` | `2.7–9.1` |
| `g1_delay2_take3` | training | 4407 | 8.814 | `0.5–2.5` | `2.5–8.8` |
| `g1_delay5_take1` | held out | 5523 | 11.046 | `0.5–3.2` | `3.2–11.0` |
| `g1_delay5_take2` | held out | 5614 | 11.228 | `0.5–4.0` | `4.0–11.2` |
| `g1_hist4_take1` | training | 3852 | 7.704 | `0.5–1.8` | `1.8–7.7` |
| `g1_hist4_take2` | training | 4348 | 8.696 | `0.5–1.3` | `1.3–8.6` |
| `g1_hist4_take3` | training | 4052 | 8.104 | `0.5–2.1` | `2.1–8.1` |
| `g1_hist8_take2` | held out | 3402 | 6.804 | `0.5–1.5` | `1.5–6.8` |
| `g1_hist8_take3` | held out | 5323 | 10.646 | `0.5–3.5` | `3.5–10.6` |
| `g1_quat_take1` | held out | 4686 | 9.372 | `0.5–3.6` | `3.6–9.3` |
| `g1_quat_take2` | held out | 5019 | 10.038 | `0.5–3.3` | `3.3–10.0` |
| `g1_quat_take3` | held out | 5236 | 10.472 | `1.0–4.9` | `4.9–10.4` |
| `g1_wn25_take1` | held out | 5261 | 10.522 | `0.5–4.6` | `4.6–10.5` |
| `g1_wn25_take2` | held out | 5953 | 11.906 | `0.5–3.1` | `3.1–11.9` |
| `g1_wn25_take3` | held out | 3981 | 7.962 | `0.5–2.7` | `2.7–7.9` |
| `g1_wn5_take1` | training | 4782 | 9.564 | `0.5–3.7` | `3.7–9.5` |
| `g1_wn5_take2` | training | 4356 | 8.712 | `0.5–2.7` | `2.7–8.7` |
| `g1_wn5_take3` | training | 4019 | 8.038 | `0.5–2.1` | `2.1–8.0` |
