# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/rosbag2_2025_10_22-07_03_51_0.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/global/history8_take2.csv` |
| command | `scripts/import_bag.py g1_hist8 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/rosbag2_2025_10_22-07_03_51_0.mcap --metadata Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/global/history8_take1.csv Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/global/history8_take2.csv Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/global/history8_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_hist8_take2 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.7720 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99954 |
| truth | kept |
| floor_m | 0.011416247599577045 |
| rate_minus_gyro_rms_radps | 0.35237328365881027 |
| gyro_rms_radps | 4.9669475331846185 |
| stance_share | [0.5173427395649618, 0.5993533215755438] |
| stance_speed_median_mps | 0.027680416545100096 |
| stance_speed_p95_mps | 0.27183363023701734 |
| stance_height_p95_m | [0.001814271396593875, 0.0014583970748225014] |
| imu_height_range_m | [0.5335380167839785, 0.9492214609188117] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
