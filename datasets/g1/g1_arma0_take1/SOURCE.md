# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/rosbag2_2025_10_22-00_29_58_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/global/armature0_take1.csv` |
| command | `scripts/import_bag.py g1_arma0 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/rosbag2_2025_10_22-00_29_58_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/global/armature0_take1.csv Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/global/armature0_take2.csv Dataset_beyondmimic/rosbag_ablation/arma0_rosbag2_2025_10_22-00_29_58/global/armature0_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_arma0_take1 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5522 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99964 |
| truth | kept |
| floor_m | 0.011710268108673816 |
| rate_minus_gyro_rms_radps | 0.1879628493089442 |
| gyro_rms_radps | 2.5809246951179055 |
| stance_share | [0.8591718644322537, 0.8884797475013151] |
| stance_speed_median_mps | 0.001962704906694759 |
| stance_speed_p95_mps | 0.07709617529396989 |
| stance_height_p95_m | [0.0004739820909010595, -0.00043412069937673884] |
| imu_height_range_m | [0.5365481903075356, 1.0038638462594514] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
