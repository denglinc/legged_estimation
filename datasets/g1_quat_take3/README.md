# `g1_quat_take3`

Continuous `10.472 s` (`T = 5236` steps at `500 Hz`, `dt = 0.002 s`) hardware recording of a 29-DoF Unitree G1 humanoid from the BeyondMimic motion-tracking dataset, with OptiTrack motion-capture ground truth and no falls (`z_min = 0.550 m`, `z_end = 0.652 m`), stored in the directory layout of `datasets/b1/`.

## Layout

```
g1_quat_take3/
├── g1_quat_take3.zarr/             Zarr v2 store (blosc/zstd): data/sensor/*, data/state/*, data/time, meta/episode_ends
├── csv/
│   ├── sensor.csv           CSV table of onboard IMU, 29 joints, and 2 sole forces (5236 rows)
│   └── state.csv            CSV table of OptiTrack ground-truth pose, velocities, foot kinematics, and contact (5236 rows)
├── robot/                   Unitree G1 29-DoF URDF, meshes, and MuJoCo MJCF
├── dataset.yaml             estimator dataset configuration (still_window_s: [1.0, 4.9], timeline_s: {'stand': [1.0, 4.9], 'skill': [4.9, 10.4]})
├── SOURCE.md                provenance from Dataset_beyondmimic.zip and OptiTrack take
├── README.md                this file
└── MANIFEST.sha256          sha256 of every file (verify with: sha256sum --strict -c MANIFEST.sha256)
```
