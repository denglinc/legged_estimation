# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/rosbag2_2025_10_22-01_17_38_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/global/quat_take2.csv` |
| command | `scripts/import_bag.py g1_quat --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/rosbag2_2025_10_22-01_17_38_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/global/quat_take1.csv Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/global/quat_take2.csv Dataset_beyondmimic/rosbag_ablation/quat_rosbag2_2025_10_22-01_17_38/global/quat_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_quat_take2 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5640 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99936 |
| truth | kept |
| floor_m | -0.0010608802550151064 |
| rate_minus_gyro_rms_radps | 0.30748209658691844 |
| gyro_rms_radps | 4.036490394262618 |
| stance_share | [0.6937636979477984, 0.7316198445905558] |
| stance_speed_median_mps | 0.014439692417289283 |
| stance_speed_p95_mps | 0.22344693879142427 |
| stance_height_p95_m | [0.0018985669678304895, 0.005187253239180939] |
| imu_height_range_m | [0.5381084580171873, 0.9679225625988082] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
