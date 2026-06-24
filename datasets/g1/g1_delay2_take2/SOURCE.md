# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/rosbag2_2025_10_22-03_50_34_0.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/global/delay2_take2.csv` |
| command | `scripts/import_bag.py g1_delay2 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/rosbag2_2025_10_22-03_50_34_0.mcap --metadata Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/global/delay2_take1.csv Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/global/delay2_take2.csv Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/global/delay2_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_delay2_take2 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.6252 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99891 |
| truth | kept |
| floor_m | 0.006015251672098598 |
| rate_minus_gyro_rms_radps | 0.2955860795370489 |
| gyro_rms_radps | 4.155772381959077 |
| stance_share | [0.6387068588903452, 0.7335080821319353] |
| stance_speed_median_mps | 0.026552030562695467 |
| stance_speed_p95_mps | 0.30248407603496014 |
| stance_height_p95_m | [0.0018639897576028224, 0.0021419077516395615] |
| imu_height_range_m | [0.4675227372661209, 0.9799316912711182] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
