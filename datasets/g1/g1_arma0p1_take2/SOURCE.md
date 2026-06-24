# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/rosbag2_2025_10_22-00_44_01_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/global/armature0.1_take2.csv` |
| command | `scripts/import_bag.py g1_arma0p1 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/rosbag2_2025_10_22-00_44_01_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/global/armature0.1_take1.csv Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/global/armature0.1_take2.csv Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/global/armature0.1_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_arma0p1_take2 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5458 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99967 |
| truth | kept |
| floor_m | 0.003885540309256752 |
| rate_minus_gyro_rms_radps | 0.2777621684025479 |
| gyro_rms_radps | 4.119631885393397 |
| stance_share | [0.643239901071723, 0.7197032151690025] |
| stance_speed_median_mps | 0.008777018398616337 |
| stance_speed_p95_mps | 0.19197946847832073 |
| stance_height_p95_m | [0.0194519821631553, 0.000626428235359693] |
| imu_height_range_m | [0.5504139242776109, 0.9411370360356153] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
