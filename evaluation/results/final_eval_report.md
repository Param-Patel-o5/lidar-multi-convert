# Final Evaluation Report (`v-paper-freeze`)

## 1. Environment, Commit & Library Versions

- **Git tag / commit:** `v-paper-freeze` (`d24c886403fb58e5aa0798b9674a4720b19a81f2`)
- **OS:** `Windows-11-10.0.26300-SP0`
- **CPU:** `Intel64 Family 6 Model 126 Stepping 5, GenuineIntel` (2 physical / 4 logical cores)
- **RAM:** `7.77 GiB`
- **Python:** `3.13.3`
- **Library Versions:**
  - `ouster-sdk`: `0.15.1`
  - `velodyne-decoder`: `3.1.0`
  - `dpkt`: `1.9.8`
  - `laspy`: `2.6.1`
  - `numpy`: `2.3.3`
  - `scipy`: `1.16.2`
  - `pandas`: `2.3.3`
  - `rich`: `14.1.0`
  - `tqdm`: `4.67.1`

---

## 2. Vendor Detection (All 13 Files)

**Accuracy:** **13/13 (100.0%)**

| # | File | True Vendor | Detected Vendor | Raw Score (Confidence) | Runner-Up (Score) |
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

---

## 3. Slice Conversion Across All 13 Files

All 13 conversions succeeded (`NaN/Inf = 0` for all files). Outputs saved to `Lidar_Converter/Output/final_eval_slices/`.

| File | `max_scans` | What `max_scans` Counts | Points Written | No-Return Dropped | XYZ BBox Min (m) | XYZ BBox Max (m) | Range Min / Max (m) |
|---|---|---|---|---|---|---|---|
| `hesai_BusyRoad.pcap` | 600 | UDP packets | 88,310 | 65,290 | [-11.585, -177.622, -10.553] | [176.590, -0.459, 25.979] | 0.8876 / 209.6083 |
| `hesai_YEG3D_Zone1.pcap` | 600 | UDP packets | 146,100 | 7,500 | [-125.263, -130.581, -9.493] | [139.827, 133.158, 25.551] | 0.4960 / 140.4399 |
| `hesai_YEG3D_Zone4.pcap` | 600 | UDP packets | 114,852 | 38,748 | [-133.797, -141.596, -17.562] | [126.247, 147.064, 23.557] | 0.5283 / 149.3316 |
| `hesai_YEG3D_Zone7.pcap` | 600 | UDP packets | 107,738 | 45,862 | [-145.824, -140.427, -15.936] | [129.789, 151.166, 25.714] | 0.9842 / 151.8556 |
| `HAP_CityRoad.lvx2` | 5 | 100k-point units | 500,000 | 20,939 | [2.455, -91.279, -1.923] | [203.572, 79.865, 35.348] | 4.4680 / 203.6129 |
| `Indoor_sampledata.lvx2` | 5 | 100k-point units | 500,000 | 271,816 | [-18.565, -9.968, -1.175] | [40.461, 52.148, 5.703] | 0.0980 / 64.6256 |
| `Outdoor_sampledata.lvx2` | 5 | 100k-point units | 500,000 | 265,656 | [-69.796, -44.749, -42.641] | [81.983, 46.011, 51.339] | 0.0987 / 82.7239 |
| `StaticCarIntersection_Livox-HAP.pcap` | 5 | 100k-point units | 500,001 | 133,791 | [0.426, -73.831, -13.281] | [199.692, 68.393, 17.202] | 0.6223 / 204.7399 |
| `OS-2-128_v2.5.1-rc.1_1024x10_20230419_100425-000.pcap` | 5 | 360° scans | 557,368 | 97,992 | [-205.906, -308.908, -49.263] | [365.401, 337.480, 62.797] | 1.2774 / 430.8802 |
| `Urban_Drive_.pcap` | 5 | 360° scans | 1,080,865 | 229,855 | [-212.696, -90.317, -8.943] | [122.943, 33.193, 15.716] | 0.7134 / 213.1200 |
| `CarLoop_Velodyne-VLP16.pcap` | 5 | 360° scans | 102,690 | *(dropped in C++)* | [-68.941, -109.340, -3.142] | [86.384, 64.655, 21.556] | 1.8178 / 110.8337 |
| `Drone_Velodyne-HDL32.pcap` | 5 | 360° scans | 142,738 | *(dropped in C++)* | [-94.850, -15.374, -33.046] | [94.481, 0.294, 15.117] | 0.4910 / 95.9194 |
| `OfficeWalking_Velodyne-VLS128.pcap` | 5 | 360° scans | 563,417 | *(dropped in C++)* | [-26.986, -25.202, -6.822] | [48.704, 50.224, 7.408] | 0.9751 / 62.5316 |

---

## 4. Throughput Benchmark (6 Decoder Paths × 3 Levels × 5 Repeats, 1 Warm-Up Discarded)

- **Raw timings CSV:** `Lidar_Converter/Output/final_eval_timings.csv` (108 rows: 18 warm-up + 90 measured runs)
- **What the timers include:**
  - **Internal (`conversion_time`):** `LiDARConverter.convert()` duration (input validation, vendor detection, wrapper init, SDK check, parsing, LAS serialization, output validation); excludes Python interpreter startup and imports.
  - **Wall-clock (`subprocess.run`):** Full CLI invocation including Python startup, imports, and `conversion_time`.

| Decoder Path | File | `max_scans` | Points | Internal Mean ± Std (pts/s) | Wall-Clock Mean ± Std (pts/s) |
|---|---|---|---|---|---|
| **Ouster** (`ouster-sdk`) | `Urban_Drive_.pcap` | 1 | 213,936 | **1,304,093 ± 296,665** | 93,789 ± 6,481 |
| **Ouster** (`ouster-sdk`) | `Urban_Drive_.pcap` | 3 | 645,583 | **1,993,593 ± 557,632** | 261,321 ± 33,602 |
| **Ouster** (`ouster-sdk`) | `Urban_Drive_.pcap` | 5 | 1,080,865 | **2,131,993 ± 434,401** | 423,981 ± 15,184 |
| **Velodyne** (`velodyne-decoder`) | `OfficeWalking_Velodyne-VLS128.pcap` | 2 | 225,489 | **1,829,763 ± 50,650** | 107,151 ± 3,677 |
| **Velodyne** (`velodyne-decoder`) | `OfficeWalking_Velodyne-VLS128.pcap` | 5 | 563,417 | **2,102,205 ± 48,499** | 251,073 ± 15,260 |
| **Velodyne** (`velodyne-decoder`) | `OfficeWalking_Velodyne-VLS128.pcap` | 10 | 1,127,124 | **1,721,062 ± 305,064** | 428,018 ± 33,739 |
| **Hesai Pandar128** (Python) | `hesai_BusyRoad.pcap` | 1,500 | 245,722 | **94,241 ± 6,021** | 53,509 ± 1,628 |
| **Hesai Pandar128** (Python) | `hesai_BusyRoad.pcap` | 3,500 | 587,498 | **94,446 ± 3,594** | 70,356 ± 2,342 |
| **Hesai Pandar128** (Python) | `hesai_BusyRoad.pcap` | 7,000 | 1,174,534 | **95,982 ± 6,215** | 81,190 ± 5,657 |
| **Hesai XT32M1X** (Python) | `hesai_YEG3D_Zone1.pcap` | 900 | 219,158 | **91,197 ± 13,900** | 49,180 ± 5,514 |
| **Hesai XT32M1X** (Python) | `hesai_YEG3D_Zone1.pcap` | 2,000 | 485,464 | **104,744 ± 2,661** | 72,538 ± 684 |
| **Hesai XT32M1X** (Python) | `hesai_YEG3D_Zone1.pcap` | 4,100 | 998,506 | **94,654 ± 17,311** | 77,168 ± 12,020 |
| **Livox PCAP** (NumPy `frombuffer`) | `StaticCarIntersection_Livox-HAP.pcap` | 2 | 200,043 | **1,113,300 ± 40,079** | 93,627 ± 5,085 |
| **Livox PCAP** (NumPy `frombuffer`) | `StaticCarIntersection_Livox-HAP.pcap` | 5 | 500,001 | **1,063,435 ± 130,972** | 209,602 ± 7,159 |
| **Livox PCAP** (NumPy `frombuffer`) | `StaticCarIntersection_Livox-HAP.pcap` | 10 | 1,000,025 | **978,852 ± 137,586** | 339,728 ± 21,843 |
| **Livox LVX2** (NumPy `frombuffer`) | `Outdoor_sampledata.lvx2` | 2 | 200,000 | **1,119,722 ± 22,060** | 92,957 ± 4,190 |
| **Livox LVX2** (NumPy `frombuffer`) | `Outdoor_sampledata.lvx2` | 5 | 500,000 | **1,035,580 ± 176,202** | 207,700 ± 7,608 |
| **Livox LVX2** (NumPy `frombuffer`) | `Outdoor_sampledata.lvx2` | 10 | 1,000,000 | **983,706 ± 89,330** | 341,877 ± 15,279 |

---

## 5. Origin & Reproducibility of the "~13× Faster Than Python-Only" Claim

- **Where it came from:** In the manuscript (Abstract, Sections 5.4.2, 6, and 7), the `~13×` average gap (and `~19×` peak) was computed across vendors as **C++ SDK-backed parsers** (Ouster `~1.31M pts/s`, Velodyne `~1.05M pts/s`) divided by **pure-Python per-point loop parsers** (Hesai `~102K pts/s`, Livox `~134K pts/s`).
- **Status on `v-paper-freeze`:**
  1. A **same-vendor** C++-vs-Python fallback comparison cannot be run because the Velodyne `dpkt` fallback and `ouster-cli` fallback were removed, and the Hesai C++ SDK is Linux-only/unbuilt on Windows.
  2. Across vendors on `v-paper-freeze`, **Livox PCAP and LVX2** now use vectorized `np.frombuffer` decoding and achieve **~1.04–1.05M pts/s** (nearly **8× faster** than the old `~134K pts/s` Python loop), leaving **pure-Python per-point loop Hesai (`~94K–97K pts/s`)** as the only `~18–20×` slower path compared to C++ Ouster/Velodyne (`~1.81M–1.88M pts/s`).
