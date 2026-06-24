# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/5ms_rosbag2_2025_10_22-03_41_01/rosbag2_2025_10_22-03_41_01_0.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/5ms_rosbag2_2025_10_22-03_41_01/global/delay5_take2.csv` |
| command | `scripts/import_bag.py g1_delay5 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/5ms_rosbag2_2025_10_22-03_41_01/rosbag2_2025_10_22-03_41_01_0.mcap --metadata Dataset_beyondmimic/rosbag_ablation/5ms_rosbag2_2025_10_22-03_41_01/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/5ms_rosbag2_2025_10_22-03_41_01/global/delay5_take1.csv Dataset_beyondmimic/rosbag_ablation/5ms_rosbag2_2025_10_22-03_41_01/global/delay5_take2.csv Dataset_beyondmimic/rosbag_ablation/5ms_rosbag2_2025_10_22-03_41_01/global/delay5_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_delay5_take2 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.6240 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99965 |
| truth | kept |
| floor_m | 0.0061814771500315335 |
| rate_minus_gyro_rms_radps | 0.23560143836778386 |
| gyro_rms_radps | 3.7874754823802084 |
| stance_share | [0.7002137513359459, 0.7361952262201639] |
| stance_speed_median_mps | 0.008565777252719349 |
| stance_speed_p95_mps | 0.20404607320156007 |
| stance_height_p95_m | [0.018443381836058148, 0.009267054212532988] |
| imu_height_range_m | [0.4401070045255756, 0.9965573136958206] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
