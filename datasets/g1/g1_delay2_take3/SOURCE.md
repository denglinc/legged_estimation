# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/rosbag2_2025_10_22-03_50_34_0.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/global/delay2_take3.csv` |
| command | `scripts/import_bag.py g1_delay2 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/rosbag2_2025_10_22-03_50_34_0.mcap --metadata Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/global/delay2_take1.csv Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/global/delay2_take2.csv Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/global/delay2_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_delay2_take3 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.6222 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99919 |
| truth | kept |
| floor_m | -0.006906914219307503 |
| rate_minus_gyro_rms_radps | 0.2567662701002209 |
| gyro_rms_radps | 4.22870700907515 |
| stance_share | [0.5899705014749262, 0.7013841615611527] |
| stance_speed_median_mps | 0.01727947849700303 |
| stance_speed_p95_mps | 0.26777748412926733 |
| stance_height_p95_m | [0.02802591086164051, 0.028462910946960907] |
| imu_height_range_m | [0.4885700300588376, 1.0165382709716535] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
