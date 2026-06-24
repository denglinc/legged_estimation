# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/rosbag2_2025_10_22-01_03_25_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/global/asap_take3.csv` |
| command | `scripts/import_bag.py g1_asap --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/rosbag2_2025_10_22-01_03_25_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/global/asap_take1.csv Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/global/asap_take2.csv Dataset_beyondmimic/rosbag_ablation/asapgain_rosbag2_2025_10_22-01_03_25/global/asap_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_asap_take3 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5624 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99964 |
| truth | kept |
| floor_m | 0.010222623865379532 |
| rate_minus_gyro_rms_radps | 0.5192343476402915 |
| gyro_rms_radps | 4.712810857297819 |
| stance_share | [0.5996924654023578, 0.6801640184520759] |
| stance_speed_median_mps | 0.003443255538359731 |
| stance_speed_p95_mps | 0.2440710261588883 |
| stance_height_p95_m | [0.0014559274992265669, 0.003513114610104084] |
| imu_height_range_m | [0.4768808521005278, 0.890852596796052] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
