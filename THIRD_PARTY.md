# Third-Party Material and Dataset Notices

This document lists third-party licenses and dataset provenance for material included in or referenced by `legged_estimation`. This repository is distributed under the root [BSD-3-Clause](LICENSE) license except where a subtree carries its own upstream notice.

- **`robots/b1/`**: Unitree B1 URDF, MJCF, and meshes carry their upstream BSD-3-Clause license; see `robots/b1/LICENSE`.
- **`robots/g1_29dof/`**: Unitree G1 29-DoF description derived from upstream `unitree_description` (BSD-3-Clause); see `robots/g1_29dof/SOURCE.md` and `robots/g1_29dof/package.xml`.
- **`datasets/b1/`**: Unitree B1 quadruped hardware recording (216 s at 200 Hz) with motion-capture ground truth, tracked via Git LFS; see `datasets/b1/SOURCE.md`.
- **`datasets/g1/`**: 33 non-fallen Unitree G1 29-DoF hardware trajectories (500 Hz) with OptiTrack motion-capture ground truth derived from the public BeyondMimic motion-tracking dataset, tracked via Git LFS; see `datasets/g1/SOURCE.md` and each trajectory directory's `SOURCE.md`. Raw BeyondMimic ROS 2 bags and additional takes from `Dataset_beyondmimic.zip` can be imported locally via `scripts/import_takes.py` and `scripts/import_bag.py`.
- **External Dependencies**: `Eigen`, `Pinocchio`, `CasADi`, `Fatrop`, `acados`, `JAX`, `NumPy`, `SciPy`, `nanobind`, `scikit-build-core`, and `legged_control2` are external dependencies governed by their respective licenses and are not relicensed here.
