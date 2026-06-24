# Source of the Unitree G1 trajectories

The 33 trajectory directories under `datasets/g1/` are converted from the publicly released **BeyondMimic** Unitree G1
hardware dataset ([beyondmimic.github.io](https://beyondmimic.github.io/), Liao et al., *BeyondMimic: From Motion
Tracking to Versatile Humanoid Control via Guided Diffusion*, `arXiv:2508.08241`).

| Field | Value |
| :--- | :--- |
| Upstream source | Public BeyondMimic hardware release (`Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1`) |
| Robot | 29-DoF Unitree G1 humanoid (`robots/g1_29dof/robot.yaml`), 500 Hz (`dt = 0.002 s`) |
| Bundled subset | 33 non-fallen takes with aligned OptiTrack motion-capture ground truth (20 training, 13 held-out; `configs/g1_takes.yaml`) |
| Excluded takes | 9 fallen ablation takes and 6 motion-capture-free logs (`walk`, `run`, `tkd_clip1`, `side_flip`, `double_high_kick`, `merge2`); importable locally via `python scripts/import_takes.py --archive /path/to/Dataset_beyondmimic.zip` |
| Bundled contents | 4653 regular files across 33 trajectory directories (2,316,085,717 bytes, 2208.79 MiB), no symlinks |
| Integrity check | `for d in datasets/g1/g1_*_take*; do (cd "$d" && [ -f MANIFEST.sha256 ] && sha256sum --strict -c MANIFEST.sha256 >/dev/null && echo "$d: OK"); done` |
| Model license | Unitree G1 URDF and meshes in each take's `robot/` carry `robot/LICENSE` (BSD-3-Clause; see root `THIRD_PARTY.md`) |

Each take directory `datasets/g1/g1_<bag>_take<i>/` carries its own `SOURCE.md` recording the exact MCAP bag path,
OptiTrack Motive CSV filename, clock offset, gyro correlation, and stance-foot consistency metrics from
`scripts/mocap_truth.py`.
