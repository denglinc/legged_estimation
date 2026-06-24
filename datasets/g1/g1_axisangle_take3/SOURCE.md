# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/axisangle_rosbag2_2025_10_22-01_24_25/fix.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/axisangle_rosbag2_2025_10_22-01_24_25/global/aa_take3.csv` |
| command | `scripts/import_bag.py g1_axisangle --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/axisangle_rosbag2_2025_10_22-01_24_25/fix.mcap --takes Dataset_beyondmimic/rosbag_ablation/axisangle_rosbag2_2025_10_22-01_24_25/global/aa_take1.csv Dataset_beyondmimic/rosbag_ablation/axisangle_rosbag2_2025_10_22-01_24_25/global/aa_take2.csv Dataset_beyondmimic/rosbag_ablation/axisangle_rosbag2_2025_10_22-01_24_25/global/aa_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_axisangle_take3 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5678 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99973 |
| truth | kept |
| floor_m | -0.0003413808567622745 |
| rate_minus_gyro_rms_radps | 0.24002398146522672 |
| gyro_rms_radps | 4.120260424053838 |
| stance_share | [0.6873782203940246, 0.6698419571335787] |
| stance_speed_median_mps | 0.009500653339701645 |
| stance_speed_p95_mps | 0.2471829238093949 |
| stance_height_p95_m | [0.025346989635241332, 0.01751733782091368] |
| imu_height_range_m | [0.5196822781255795, 1.0029273520749244] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
