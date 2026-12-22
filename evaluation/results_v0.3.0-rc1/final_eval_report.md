# Final Evaluation Report (`v0.3.0-rc1`)

## 1. Environment, Commit & Library Versions

- **Tag / Commit:** `v0.3.0-rc1` (`5e5874414463228cd73b4b555aac35b1907ed5de`)
- **Package loaded from:** `E:\SOP\Lidar_Converter\__init__.py` (`0.3.0`)
- **OS:** `Windows-11-10.0.26300-SP0`
- **CPU:** `Intel64 Family 6 Model 126 Stepping 5, GenuineIntel` (2 physical / 4 logical cores)
- **RAM:** `7.77 GiB`
- **Python:** `3.13.3`
- **Library versions:** `ouster-sdk` `0.15.1`, `velodyne-decoder` `3.1.0`, `dpkt` `1.9.8`, `laspy` `2.6.1`, `numpy` `2.3.3`, `scipy` `1.16.2`, `pandas` `2.3.3`, `rich` `15.0.0`, `tqdm` `4.67.1`, `psutil` `5.9.8`

## 2. Baseline (`cleanup_baseline_v2`) & Detection Verification

- **Detection accuracy:** 13/13
- **Point-array hash & header mismatches vs `cleanup_baseline_v2`:** 0
- **Ablation CSV vs `cleanup_baseline_v2`:** PASS (byte-identical to cleanup_baseline_v2/detection_ablation.csv)

| # | File | True Vendor | Detected | Score (Conf %) | Runner-Up |
|---|---|---|---|---|---|
| 1 | `hesai_BusyRoad.pcap` | hesai | hesai | 7.00 (48.28%) | velodyne (3.75) |
| 2 | `hesai_YEG3D_Zone1.pcap` | hesai | hesai | 9.00 (62.07%) | velodyne (3.75) |
| 3 | `hesai_YEG3D_Zone4.pcap` | hesai | hesai | 9.00 (62.07%) | velodyne (3.75) |
| 4 | `hesai_YEG3D_Zone7.pcap` | hesai | hesai | 9.00 (62.07%) | velodyne (3.75) |
| 5 | `HAP_CityRoad.lvx2` | livox | livox | 3.25 (22.41%) | None (0.00) |
| 6 | `Indoor_sampledata.lvx2` | livox | livox | 3.25 (22.41%) | None (0.00) |
| 7 | `Outdoor_sampledata.lvx2` | livox | livox | 3.25 (22.41%) | None (0.00) |
| 8 | `StaticCarIntersection_Livox-HAP.pcap` | livox | livox | 5.75 (39.66%) | ouster (0.25) |
| 9 | `OS-2-128_v2.5.1-rc.1_1024x10_20230419_100425-000.pcap` | ouster | ouster | 5.72 (39.45%) | hesai (0.25) |
| 10 | `Urban_Drive_.pcap` | ouster | ouster | 8.25 (56.90%) | hesai (0.25) |
| 11 | `CarLoop_Velodyne-VLP16.pcap` | velodyne | velodyne | 8.72 (60.14%) | hesai (5.47) |
| 12 | `Drone_Velodyne-HDL32.pcap` | velodyne | velodyne | 8.92 (61.52%) | hesai (5.67) |
| 13 | `OfficeWalking_Velodyne-VLS128.pcap` | velodyne | velodyne | 8.96 (61.79%) | hesai (5.71) |

## 3. Throughput & Peak Memory (5 Repeats, 1 Warm-Up Discarded)

- Peak memory sampled via `psutil.Process.memory_info().rss` every 50 ms.
- Raw timings saved to `evaluation/results_v0.3.0-rc1/final_eval_timings.csv`.

| Path | File | `max_scans` | Points | Internal Mean ± Std (pts/s) | CV (%) | Wall Mean ± Std (pts/s) | Peak RSS Mean / Max (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ouster` | `Urban_Drive_.pcap` | 1 | 213,936 | 1,295,288 ± 179,690 | 13.87% | 83,880 ± 8,182 | 4.0 / 4.0 |
| `ouster` | `Urban_Drive_.pcap` | 3 | 645,583 | 2,041,445 ± 448,896 | 21.99% | 290,071 ± 17,061 | 4.0 / 4.1 |
| `ouster` | `Urban_Drive_.pcap` | 5 | 1,080,865 | 2,096,961 ± 278,251 | 13.27% | 487,632 ± 18,843 | 4.0 / 4.0 |
| `velodyne` | `OfficeWalking_Velodyne-VLS128.pcap` | 2 | 225,489 | 1,646,487 ± 421,284 | 25.59% | 100,401 ± 16,102 | 4.1 / 4.1 |
| `velodyne` | `OfficeWalking_Velodyne-VLS128.pcap` | 5 | 563,417 | 1,767,090 ± 599,026 | 33.90% | 255,949 ± 37,482 | 4.0 / 4.0 |
| `velodyne` | `OfficeWalking_Velodyne-VLS128.pcap` | 10 | 1,127,124 | 1,816,223 ± 324,437 | 17.86% | 469,613 ± 43,969 | 4.0 / 4.1 |
| `hesai_pandar128` | `hesai_BusyRoad.pcap` | 1,500 | 245,722 | 99,732 ± 6,181 | 6.20% | 58,654 ± 1,894 | 4.0 / 4.0 |
| `hesai_pandar128` | `hesai_BusyRoad.pcap` | 3,500 | 587,498 | 107,245 ± 1,612 | 1.50% | 79,837 ± 1,125 | 4.0 / 4.0 |
| `hesai_pandar128` | `hesai_BusyRoad.pcap` | 7,000 | 1,174,534 | 96,176 ± 8,999 | 9.36% | 82,508 ± 6,591 | 4.0 / 4.0 |
| `hesai_xt32m1x` | `hesai_YEG3D_Zone1.pcap` | 900 | 219,158 | 92,804 ± 14,074 | 15.16% | 50,172 ± 6,079 | 4.0 / 4.0 |
| `hesai_xt32m1x` | `hesai_YEG3D_Zone1.pcap` | 2,000 | 485,464 | 115,404 ± 2,312 | 2.00% | 80,044 ± 815 | 4.1 / 4.1 |
| `hesai_xt32m1x` | `hesai_YEG3D_Zone1.pcap` | 4,100 | 998,506 | 116,128 ± 1,664 | 1.43% | 95,337 ± 871 | 4.0 / 4.0 |
| `livox_pcap` | `StaticCarIntersection_Livox-HAP.pcap` | 2 | 200,043 | 1,210,324 ± 96,649 | 7.99% | 107,505 ± 5,485 | 4.0 / 4.0 |
| `livox_pcap` | `StaticCarIntersection_Livox-HAP.pcap` | 5 | 500,001 | 1,185,168 ± 192,883 | 16.27% | 234,994 ± 11,956 | 4.0 / 4.0 |
| `livox_pcap` | `StaticCarIntersection_Livox-HAP.pcap` | 10 | 1,000,025 | 1,228,643 ± 90,509 | 7.37% | 402,885 ± 9,272 | 4.0 / 4.0 |
| `livox_lvx2` | `Outdoor_sampledata.lvx2` | 2 | 200,000 | 1,116,205 ± 165,399 | 14.82% | 107,622 ± 4,928 | 4.1 / 4.2 |
| `livox_lvx2` | `Outdoor_sampledata.lvx2` | 5 | 500,000 | 1,232,428 ± 50,228 | 4.08% | 235,772 ± 15,899 | 4.0 / 4.0 |
| `livox_lvx2` | `Outdoor_sampledata.lvx2` | 10 | 1,000,000 | 1,062,362 ± 72,687 | 6.84% | 382,822 ± 3,106 | 4.0 / 4.0 |

## 4. 8-Repeat Reruns (Levels with Initial CV > 15%)

| Path | File | `max_scans` | Points | Internal Mean ± Std (pts/s) | CV (%) | Wall Mean ± Std (pts/s) | Peak RSS Mean / Max (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `ouster` | `Urban_Drive_.pcap` | 3 | 645,583 | 2,454,682 ± 239,840 | 9.77% | 321,008 ± 20,550 | 4.1 / 4.4 |
| `velodyne` | `OfficeWalking_Velodyne-VLS128.pcap` | 2 | 225,489 | 1,908,224 ± 318,237 | 16.68% | 113,076 ± 12,775 | 4.1 / 4.5 |
| `velodyne` | `OfficeWalking_Velodyne-VLS128.pcap` | 5 | 563,417 | 2,059,147 ± 284,136 | 13.80% | 268,373 ± 30,392 | 4.0 / 4.0 |
| `velodyne` | `OfficeWalking_Velodyne-VLS128.pcap` | 10 | 1,127,124 | 1,733,216 ± 342,226 | 19.75% | 468,422 ± 53,759 | 4.0 / 4.0 |
| `hesai_xt32m1x` | `hesai_YEG3D_Zone1.pcap` | 900 | 219,158 | 101,553 ± 13,314 | 13.11% | 55,894 ± 4,773 | 4.0 / 4.0 |
| `livox_pcap` | `StaticCarIntersection_Livox-HAP.pcap` | 5 | 500,001 | 1,192,926 ± 226,860 | 19.02% | 235,281 ± 15,353 | 4.1 / 4.1 |
