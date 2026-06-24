# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/axisangle_rosbag2_2025_10_22-01_24_25/fix.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/axisangle_rosbag2_2025_10_22-01_24_25/global/aa_take1.csv` |
| command | `scripts/import_bag.py g1_axisangle --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/axisangle_rosbag2_2025_10_22-01_24_25/fix.mcap --takes Dataset_beyondmimic/rosbag_ablation/axisangle_rosbag2_2025_10_22-01_24_25/global/aa_take1.csv Dataset_beyondmimic/rosbag_ablation/axisangle_rosbag2_2025_10_22-01_24_25/global/aa_take2.csv Dataset_beyondmimic/rosbag_ablation/axisangle_rosbag2_2025_10_22-01_24_25/global/aa_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_axisangle_take1 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5626 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99950 |
| truth | kept |
| floor_m | 0.02165507302379749 |
| rate_minus_gyro_rms_radps | 0.2609375903445127 |
| gyro_rms_radps | 4.220619522401238 |
| stance_share | [0.6724793203666443, 0.6749385200089425] |
| stance_speed_median_mps | 0.03341405078229106 |
| stance_speed_p95_mps | 0.2727275338181934 |
| stance_height_p95_m | [-3.8283030624419734e-05, 0.0030803616686999264] |
| imu_height_range_m | [0.5016000726479997, 0.9859954018916175] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
