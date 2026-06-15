# `g1_arma0_take1`

Continuous `26.614 s` (`T = 13307` steps at `500 Hz`, `dt = 0.002 s`) hardware recording of a 29-DoF Unitree G1 humanoid from the BeyondMimic motion-tracking dataset, with OptiTrack motion-capture ground truth and no falls (`z_min = 0.537 m`, `z_end = 0.650 m`), stored in the directory layout of `datasets/b1/`.

## Layout

```
g1_arma0_take1/
├── g1_arma0_take1.zarr/             Zarr v2 store (blosc/zstd): data/sensor/*, data/state/*, data/time, meta/episode_ends
├── csv/
│   ├── sensor.csv           CSV table of onboard IMU, 29 joints, and 2 sole forces (13307 rows)
│   └── state.csv            CSV table of OptiTrack ground-truth pose, velocities, foot kinematics, and contact (13307 rows)
├── robot/                   Unitree G1 29-DoF URDF, meshes, and MuJoCo MJCF
├── dataset.yaml             estimator dataset configuration (still_window_s: [0.5, 19.8], timeline_s: {'stand': [0.5, 19.8], 'skill': [19.8, 26.6]})
├── SOURCE.md                provenance from Dataset_beyondmimic.zip and OptiTrack take
├── README.md                this file
└── MANIFEST.sha256          sha256 of every file (verify with: sha256sum --strict -c MANIFEST.sha256)
```
