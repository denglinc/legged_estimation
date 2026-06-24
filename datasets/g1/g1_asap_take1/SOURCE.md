# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/rosbag2_2025_10_22-01_03_25_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/global/asap_take1.csv` |
| command | `scripts/import_bag.py g1_asap --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/rosbag2_2025_10_22-01_03_25_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/global/asap_take1.csv Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/global/asap_take2.csv Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/global/asap_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_asap_take1 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5570 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99948 |
| truth | kept |
| floor_m | 0.017129865193863503 |
| rate_minus_gyro_rms_radps | 0.3885266198916969 |
| gyro_rms_radps | 3.7492665178162548 |
| stance_share | [0.7255063395356496, 0.7809978593775728] |
| stance_speed_median_mps | 0.003311351462400099 |
| stance_speed_p95_mps | 0.2182638443710623 |
| stance_height_p95_m | [-7.85798371732982e-06, 5.3416131834160794e-05] |
| imu_height_range_m | [0.5002848321391122, 0.9157479334814121] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
