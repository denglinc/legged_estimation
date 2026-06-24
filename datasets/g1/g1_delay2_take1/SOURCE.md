# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/rosbag2_2025_10_22-03_50_34_0.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/global/delay2_take1.csv` |
| command | `scripts/import_bag.py g1_delay2 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/rosbag2_2025_10_22-03_50_34_0.mcap --metadata Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/global/delay2_take1.csv Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/global/delay2_take2.csv Dataset_beyondmimic/rosbag_ablation/2ms_rosbag2_2025_10_22-03_50_34/global/delay2_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_delay2_take1 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.6194 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99928 |
| truth | kept |
| floor_m | 0.01885695262156195 |
| rate_minus_gyro_rms_radps | 0.2602093780882875 |
| gyro_rms_radps | 3.9015400817532204 |
| stance_share | [0.6823840060354583, 0.7580158430780838] |
| stance_speed_median_mps | 0.023450827813608847 |
| stance_speed_p95_mps | 0.23498930356591644 |
| stance_height_p95_m | [0.0008298091361308002, 0.0010081652408710272] |
| imu_height_range_m | [0.43986658251683436, 0.968251374099556] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
