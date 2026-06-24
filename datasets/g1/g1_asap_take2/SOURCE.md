# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/rosbag2_2025_10_22-01_03_25_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/global/asap_take2.csv` |
| command | `scripts/import_bag.py g1_asap --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/rosbag2_2025_10_22-01_03_25_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/global/asap_take1.csv Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/global/asap_take2.csv Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/global/asap_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_asap_take2 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5582 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99966 |
| truth | kept |
| floor_m | -0.0007012914198672449 |
| rate_minus_gyro_rms_radps | 0.44606919458079025 |
| gyro_rms_radps | 4.304605320907676 |
| stance_share | [0.6455288048151333, 0.6953998280309545] |
| stance_speed_median_mps | 0.018131317486072763 |
| stance_speed_p95_mps | 0.15506359490864513 |
| stance_height_p95_m | [0.015319510937696946, 0.010890851074631057] |
| imu_height_range_m | [0.505722421926563, 0.9082592431576391] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
