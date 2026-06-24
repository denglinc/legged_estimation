# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/rosbag2_2025_10_22-00_54_05_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/global/nf5_take2.csv` |
| command | `scripts/import_bag.py g1_wn5 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/rosbag2_2025_10_22-00_54_05_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/global/nf5_take1.csv Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/global/nf5_take2.csv Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/global/nf5_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_wn5_take2 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5534 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99963 |
| truth | kept |
| floor_m | 0.00259910148589787 |
| rate_minus_gyro_rms_radps | 0.39847794189801805 |
| gyro_rms_radps | 4.488374590343638 |
| stance_share | [0.587465564738292, 0.6852617079889807] |
| stance_speed_median_mps | 0.0241579976470276 |
| stance_speed_p95_mps | 0.21534154136419825 |
| stance_height_p95_m | [0.012684096672774602, 0.004679507559237387] |
| imu_height_range_m | [0.4989330781616658, 0.9532121497414203] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
