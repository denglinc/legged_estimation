# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/rosbag2_2025_10_22-00_48_58_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/global/armature10_take3.csv` |
| command | `scripts/import_bag.py g1_arma10 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/rosbag2_2025_10_22-00_48_58_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/global/armature10_take1.csv Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/global/armature10_take2.csv Dataset_beyondmimic/rosbag_ablation/arma10_rosbag2_2025_10_22-00_48_58/global/armature10_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_arma10_take3 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5508 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99921 |
| truth | kept |
| floor_m | 0.01856488964414066 |
| rate_minus_gyro_rms_radps | 0.26151989028327727 |
| gyro_rms_radps | 4.357247846089689 |
| stance_share | [0.5945879458794588, 0.6762607626076261] |
| stance_speed_median_mps | 0.03466674523977418 |
| stance_speed_p95_mps | 0.27124030887303274 |
| stance_height_p95_m | [0.003033232052805689, 0.012738632545051597] |
| imu_height_range_m | [0.5253096520268861, 0.958871784522155] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
