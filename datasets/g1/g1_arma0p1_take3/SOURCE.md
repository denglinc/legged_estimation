# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/rosbag2_2025_10_22-00_44_01_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/global/armature0.1_take3.csv` |
| command | `scripts/import_bag.py g1_arma0p1 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/rosbag2_2025_10_22-00_44_01_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/global/armature0.1_take1.csv Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/global/armature0.1_take2.csv Dataset_beyondmimic/rosbag_ablation/arma0.1_rosbag2_2025_10_22-00_44_01/global/armature0.1_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_arma0p1_take3 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5448 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99983 |
| truth | kept |
| floor_m | 0.011762683534638718 |
| rate_minus_gyro_rms_radps | 0.31043251782618675 |
| gyro_rms_radps | 4.263046706315965 |
| stance_share | [0.6137272323411816, 0.7136828076410484] |
| stance_speed_median_mps | 0.002088607803712709 |
| stance_speed_p95_mps | 0.1972282891446578 |
| stance_height_p95_m | [0.001021742755908861, 0.0011923242462169778] |
| imu_height_range_m | [0.5521835669715452, 0.9670984249623656] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
