# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/rosbag2_2025_10_22-00_57_52_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/global/nf25_take3.csv` |
| command | `scripts/import_bag.py g1_wn25 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/rosbag2_2025_10_22-00_57_52_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/global/nf25_take1.csv Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/global/nf25_take2.csv Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/global/nf25_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_wn25_take3 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5566 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99944 |
| truth | kept |
| floor_m | -0.0027423640189301324 |
| rate_minus_gyro_rms_radps | 0.46666308756830316 |
| gyro_rms_radps | 4.51607590281181 |
| stance_share | [0.5571464456166793, 0.5857824667169053] |
| stance_speed_median_mps | 0.0030078960583751297 |
| stance_speed_p95_mps | 0.24931538172615725 |
| stance_height_p95_m | [0.02592111198470989, 0.020440667622861203] |
| imu_height_range_m | [0.5631410582845942, 1.0098961297622993] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
