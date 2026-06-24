# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/rosbag2_2025_10_22-00_29_58_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/global/armature0_take3.csv` |
| command | `scripts/import_bag.py g1_arma0 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/rosbag2_2025_10_22-00_29_58_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/global/armature0_take1.csv Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/global/armature0_take2.csv Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/global/armature0_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_arma0_take3 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5414 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99980 |
| truth | kept |
| floor_m | -0.001901188501520823 |
| rate_minus_gyro_rms_radps | 0.26769281344902296 |
| gyro_rms_radps | 3.9293856664693734 |
| stance_share | [0.6946764091858038, 0.7258176757132916] |
| stance_speed_median_mps | 0.007190526560779489 |
| stance_speed_p95_mps | 0.14138837414366628 |
| stance_height_p95_m | [0.011183998939885203, 0.007495667096971752] |
| imu_height_range_m | [0.5543818714841982, 1.0207737894010862] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
