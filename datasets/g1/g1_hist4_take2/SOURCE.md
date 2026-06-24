# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/rosbag2_2025_10_22-07_00_11_0.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/global/history4_take2.csv` |
| command | `scripts/import_bag.py g1_hist4 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/rosbag2_2025_10_22-07_00_11_0.mcap --metadata Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/global/history4_take1.csv Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/global/history4_take2.csv Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/global/history4_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_hist4_take2 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.7650 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99940 |
| truth | kept |
| floor_m | -1.4282841802548685e-05 |
| rate_minus_gyro_rms_radps | 0.3139648554398765 |
| gyro_rms_radps | 4.320356988758581 |
| stance_share | [0.5795768169273229, 0.6839926402943882] |
| stance_speed_median_mps | 0.03834018239954601 |
| stance_speed_p95_mps | 0.2699795051348395 |
| stance_height_p95_m | [0.022477646889913848, 0.026281708019038903] |
| imu_height_range_m | [0.5132227297207737, 0.9676333962630776] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
