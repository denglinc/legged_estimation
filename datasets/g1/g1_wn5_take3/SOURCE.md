# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/rosbag2_2025_10_22-00_54_05_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/global/nf5_take3.csv` |
| command | `scripts/import_bag.py g1_wn5 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/rosbag2_2025_10_22-00_54_05_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/global/nf5_take1.csv Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/global/nf5_take2.csv Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/global/nf5_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_wn5_take3 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5528 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99981 |
| truth | kept |
| floor_m | 0.016525918417970187 |
| rate_minus_gyro_rms_radps | 0.36202300411410704 |
| gyro_rms_radps | 4.635214723801265 |
| stance_share | [0.5862154764866883, 0.6524010947997014] |
| stance_speed_median_mps | 0.014920191759075344 |
| stance_speed_p95_mps | 0.2357797044048008 |
| stance_height_p95_m | [0.0022632726905509604, -0.0019315305318705087] |
| imu_height_range_m | [0.4723575222066218, 0.9101037866969119] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
