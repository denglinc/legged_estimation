# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/rosbag2_2025_10_22-01_17_38_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/global/quat_take1.csv` |
| command | `scripts/import_bag.py g1_quat --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/rosbag2_2025_10_22-01_17_38_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/global/quat_take1.csv Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/global/quat_take2.csv Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/global/quat_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_quat_take1 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5646 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99946 |
| truth | kept |
| floor_m | 0.006316748170821562 |
| rate_minus_gyro_rms_radps | 0.3021364608247959 |
| gyro_rms_radps | 4.14531144755035 |
| stance_share | [0.6705078958600086, 0.7332479726845924] |
| stance_speed_median_mps | 0.0030566759382430904 |
| stance_speed_p95_mps | 0.25659009352437906 |
| stance_height_p95_m | [0.0019824364918831217, 0.010832050101475005] |
| imu_height_range_m | [0.527378461156268, 0.956582088315056] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
