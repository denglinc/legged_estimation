# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/rosbag2_2025_10_22-00_54_05_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/global/nf5_take1.csv` |
| command | `scripts/import_bag.py g1_wn5 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/rosbag2_2025_10_22-00_54_05_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/global/nf5_take1.csv Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/global/nf5_take2.csv Dataset_beyondmimic/rosbag_ablation/wn5_rosbag2_2025_10_22-00_54_05/global/nf5_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_wn5_take1 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5546 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99932 |
| truth | kept |
| floor_m | 0.018750085789936533 |
| rate_minus_gyro_rms_radps | 0.35903612081753367 |
| gyro_rms_radps | 4.176052398418348 |
| stance_share | [0.657883730656629, 0.7107904642409034] |
| stance_speed_median_mps | 0.003990643095901482 |
| stance_speed_p95_mps | 0.2277173487510515 |
| stance_height_p95_m | [-0.0007932040768440507, 0.0008778767250682046] |
| imu_height_range_m | [0.4712109625676061, 0.9208112152444161] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
