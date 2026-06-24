# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/rosbag2_2025_10_22-07_00_11_0.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/global/history4_take1.csv` |
| command | `scripts/import_bag.py g1_hist4 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/rosbag2_2025_10_22-07_00_11_0.mcap --metadata Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/global/history4_take1.csv Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/global/history4_take2.csv Dataset_beyondmimic/rosbag_ablation/hist4_rosbag2_2025_10_22-07_00_11/global/history4_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_hist4_take1 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.7662 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99740 |
| truth | kept |
| floor_m | 0.019900436508556996 |
| rate_minus_gyro_rms_radps | 0.4323042596938421 |
| gyro_rms_radps | 4.668669743166961 |
| stance_share | [0.5776220145379024, 0.6251298026998962] |
| stance_speed_median_mps | 0.05777660706957457 |
| stance_speed_p95_mps | 0.48003797594304315 |
| stance_height_p95_m | [0.0015466232277815475, 0.00442442602516833] |
| imu_height_range_m | [0.5446949692655658, 0.955879861874929] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
