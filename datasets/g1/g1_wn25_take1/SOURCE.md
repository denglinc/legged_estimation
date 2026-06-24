# Source of this snapshot

One OptiTrack take of the BeyondMimic ablation and the part of its bag the take covers, imported once by
scripts/import_bag.py --takes, the bag's takes aligned and calibrated together (scripts/mocap_truth.py): the store, the
take's CSV and the bag's files, listed in `MANIFEST.sha256`; `dataset.yaml` and this file are written with them.

| | |
| --- | --- |
| source | `/home/denglinc/Downloads/Dataset_beyondmimic.zip`, sha256 `540d04571791dc8c684443a6334d7e74bef61a1c231237a9f5f9dfacd4647ae1` |
| bag | `Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/rosbag2_2025_10_22-00_57_52_0_filter.mcap` |
| take | `Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/global/nf25_take1.csv` |
| command | `scripts/import_bag.py g1_wn25 --zip /home/denglinc/Downloads/Dataset_beyondmimic.zip --member Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/rosbag2_2025_10_22-00_57_52_0_filter.mcap --metadata Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/metadata.yaml --takes Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/global/nf25_take1.csv Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/global/nf25_take2.csv Dataset_beyondmimic/rosbag_ablation/wn25_rosbag2_2025_10_22-00_57_52/global/nf25_take3.csv --robot g1_29dof --settings-of g1_walk --mocap-utc-offset-h -7.0` |
| check | `cd datasets/g1/g1_wn25_take1 && sha256sum --strict -c MANIFEST.sha256` |
| clock | offset +0.5570 s from the mocap PC's clock to the stamps, the two rates' magnitudes correlating at 0.99939 |
| truth | kept |
| floor_m | 0.01639060969914813 |
| rate_minus_gyro_rms_radps | 0.4130806208042342 |
| gyro_rms_radps | 3.9302460334342126 |
| stance_share | [0.6781980612050941, 0.6690743204713933] |
| stance_speed_median_mps | 0.003307941949740738 |
| stance_speed_p95_mps | 0.22494680524793656 |
| stance_height_p95_m | [-0.0005258744262772009, 0.0006255471533161361] |
| imu_height_range_m | [0.5384426310965615, 0.9944113211953287] |

The dataset's licence is not stated in the archive: read it as data, and ask before publishing it.
