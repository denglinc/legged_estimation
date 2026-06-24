# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/rosbag2_2025_10_22-00_57_52_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/global/nf25_take2.csv` |
| command | `scripts/import_bag.py g1_wn25 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/rosbag2_2025_10_22-00_57_52_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/global/nf25_take1.csv Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/global/nf25_take2.csv Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/global/nf25_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_wn25_take2 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5560 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99901 |
| truth | kept |
| floor_m | -0.0024389843510684295 |
| rate_minus_gyro_rms_radps | 0.40301501022039765 |
| gyro_rms_radps | 3.653902498606334 |
| stance_share | [0.6883924071896522, 0.7265244414580884] |
| stance_speed_median_mps | 0.014181874608779989 |
| stance_speed_p95_mps | 0.1668752591416756 |
| stance_height_p95_m | [0.007080204127807821, -0.0011854962566091197] |
| imu_height_range_m | [0.5468563337437282, 0.9998886268827094] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
