# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/rosbag2_2025_10_22-00_48_58_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/global/armature10_take2.csv` |
| command | `scripts/import_bag.py g1_arma10 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/rosbag2_2025_10_22-00_48_58_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/global/armature10_take1.csv Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/global/armature10_take2.csv Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/global/armature10_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_arma10_take2 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5516 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99968 |
| truth | kept |
| floor_m | 0.0017245415110510032 |
| rate_minus_gyro_rms_radps | 0.1973964618223866 |
| gyro_rms_radps | 3.2512280587149496 |
| stance_share | [0.7615658362989324, 0.7848343826991514] |
| stance_speed_median_mps | 0.016909139593717794 |
| stance_speed_p95_mps | 0.1630104376305357 |
| stance_height_p95_m | [0.021572469599912884, 0.022726897038799272] |
| imu_height_range_m | [0.5260281061437488, 0.982245605998904] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
