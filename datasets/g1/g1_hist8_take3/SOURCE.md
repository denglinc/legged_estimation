# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/rosbag2_2025_10_22-07_03_51_0.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/global/history8_take3.csv` |
| command | `scripts/import_bag.py g1_hist8 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/rosbag2_2025_10_22-07_03_51_0.mcap --metadata Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/global/history8_take1.csv Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/global/history8_take2.csv Dataset_beyondmimic/rosbag_ablation/hist8_rosbag2_2025_10_22-07_03_51/global/history8_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_hist8_take3 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.7666 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99961 |
| truth | kept |
| floor_m | 0.00017996668662589865 |
| rate_minus_gyro_rms_radps | 0.28615308400088546 |
| gyro_rms_radps | 3.96921599771323 |
| stance_share | [0.6507608491452188, 0.7073079090738306] |
| stance_speed_median_mps | 0.014916693786983076 |
| stance_speed_p95_mps | 0.19670703042001697 |
| stance_height_p95_m | [0.026617821586452216, 0.022704837698027423] |
| imu_height_range_m | [0.5534311714222642, 0.9706354788306243] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
