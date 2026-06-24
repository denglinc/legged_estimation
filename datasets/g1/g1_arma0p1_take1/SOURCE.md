# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/rosbag2_2025_10_22-00_44_01_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/global/armature0.1_take1.csv` |
| command | `scripts/import_bag.py g1_arma0p1 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/rosbag2_2025_10_22-00_44_01_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/global/armature0.1_take1.csv Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/global/armature0.1_take2.csv Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/global/armature0.1_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_arma0p1_take1 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5442 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99948 |
| truth | kept |
| floor_m | 0.01227642305954596 |
| rate_minus_gyro_rms_radps | 0.2684607052696994 |
| gyro_rms_radps | 3.780723509609617 |
| stance_share | [0.6981943250214961, 0.7783319002579535] |
| stance_speed_median_mps | 0.0019031288029032188 |
| stance_speed_p95_mps | 0.22776885189042048 |
| stance_height_p95_m | [0.0030345811044671686, -0.0006650219308361183] |
| imu_height_range_m | [0.5411921706651017, 0.9037314441694888] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
