# Evaluation Dataset Provenance & Technical Metadata

This document records the provenance, capture metadata, file sizes, and packet/header characteristics of the 8 LiDAR sample files in `Lidar_Converter/Sample_Data/` (git-ignored due to file size). It is maintained as a reference for manuscript revisions, reproducibility notes, and dataset citations.

---

## Summary Table

| # | Filename | Vendor | Sensor Model | Format | Size (Bytes / Human) | Capture Timestamp (UTC) | Likely Source Organization | Source URL | Confidence |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `hesai_BusyRoad.pcap` | Hesai | Pandar128E3X (128ch) | `.pcap` | 3,732,246,248 (3.48 GiB) | `2021-10-27T05:01:42Z` | Hesai Technology / MathWorks (MATLAB Lidar Toolbox) | https://www.mathworks.com/help/lidar/ | **Confirmed** |
| 2 | `Outdoor_sampledata.lvx2` | Livox | Mid-360 (3-unit array) | `.lvx2` | 596,630,675 (569.0 MiB) | — *(LVX2 v2.0.0.0)* | Livox Technology | https://www.livoxtech.com/mid-360/downloads | **Confirmed** |
| 3 | `StaticCarIntersection_Livox-HAP.pcap` | Livox | HAP | `.pcap` | 633,380,066 (604.0 MiB) | `2024-09-24T09:41:21Z` | Livox Technology | https://www.livoxtech.com/hap/downloads | **Likely** |
| 4 | `OS-2-128_v2.5.1-rc.1_1024x10_20230419_100425-000.pcap` | Ouster | OS-2-128 | `.pcap` (+ `.json`) | 4,595,966,862 (4.28 GiB) | `2023-04-19T17:04:26Z` | Ouster, Inc. (Ouster Studio / Sample Data) | https://studio.ouster.com | **Confirmed** |
| 5 | `Urban_Drive_.pcap` | Ouster | **OS-0-128** | `.pcap` (+ `.json`) | 5,153,249,328 (4.80 GiB) | `2024-06-25T23:24:16Z` | Ouster, Inc. (Ouster SDK / Sample Data) | https://static.ouster.dev/sdk-docs/latest/ppling/download.html | **Confirmed** |
| 6 | `CarLoop_Velodyne-VLP16.pcap` | Velodyne | VLP-16 | `.pcap` | 140,869,500 (134.3 MiB) | `2018-09-04T22:51:30Z` | Velodyne Lidar / Kitware (VeloView) | https://gitlab.com/Kitware/LidarView | **Likely** |
| 7 | `Drone_Velodyne-HDL32.pcap` | Velodyne | HDL-32E | `.pcap` | 680,106,122 (648.6 MiB) | `2018-12-05T09:28:13Z` | Velodyne Lidar / Kitware (VeloView) | https://gitlab.com/Kitware/LidarView | **Likely** |
| 8 | `OfficeWalking_Velodyne-VLS128.pcap` | Velodyne | VLS-128 | `.pcap` | 2,492,920,366 (2.32 GiB) | `2019-06-18T10:29:45Z` | Velodyne Lidar / Kitware (VeloView) | https://gitlab.com/Kitware/LidarView | **Likely** |
| 9 | `HAP_CityRoad.lvx2` | Livox | HAP | `.lvx2` | 185,884,691 (177.3 MiB) | — *(LVX2 v2.0.0.0)* | Livox Technology (HAP Downloads) | https://terra-1-g.djicdn.com/65c028cd298f4669a7f0e40e50ba1131/HAP/downloads/%E5%9F%8E%E5%B8%82%E9%81%93%E8%B7%AF.lvx2 | **Confirmed** |
| 10 | `Indoor_sampledata.lvx2` | Livox | Mid-360 | `.lvx2` | 222,540,611 (212.2 MiB) | — *(LVX2 v2.0.0.0)* | Livox Technology (Mid-360 Downloads) | https://terra-1-g.djicdn.com/65c028cd298f4669a7f0e40e50ba1131/Mid360/Indoor_sampledata.lvx2 | **Confirmed** |

---

## Per-File Technical Notes

### 1. `hesai_BusyRoad.pcap`
- **Local path:** `Lidar_Converter/Sample_Data/hesai/hesai_BusyRoad.pcap`
- **Companion files:** `Lidar_Converter/Sample_Data/hesai/license.Rights` (`Copyright 2021, Hesai Technology Co., Ltd.`), and root `Pandar128_Angle_Correction_File-2.csv`.
- **Packet signature:** `192.168.1.201:10000 -> 255.255.255.255:2368`, UDP payload `861` bytes, `0xEEFF` pre-header, `laser_num = 128` (`Pandar128E3X`).
- **Provenance:** Matches MathWorks MATLAB Lidar Toolbox `hesai_BusyRoad.zip` (`hesaiFileReader` example), redistributed under Hesai Technology Co., Ltd.'s 2021 dataset license.

### 2. `Outdoor_sampledata.lvx2`
- **Local path:** `Lidar_Converter/Sample_Data/Livox/Outdoor_sampledata.lvx2`
- **Header metadata:** Magic `b"livox_tech"`, LVX2 version `[2, 0, 0, 0]`, `dev_cnt = 3`, first device serial number `47MDK9DF710030` (Livox Mid-360).
- **Provenance:** Official Livox Technology Mid-360 multi-device outdoor sample recording (`Outdoor_sampledata.lvx2`).

### 3. `StaticCarIntersection_Livox-HAP.pcap`
- **Local path:** `Lidar_Converter/Sample_Data/Livox/StaticCarIntersection_Livox-HAP.pcap`
- **Packet signature:** `192.168.0.200:57000 -> 255.255.255.255:57000`, UDP payload `1380` bytes, captured `2024-09-24T09:41:21Z`.
- **Provenance:** Livox HAP sample capture; filename follows local `Scenario_Vendor-Model.pcap` convention.

### 4. `OS-2-128_v2.5.1-rc.1_1024x10_20230419_100425-000.pcap`
- **Local path:** `Lidar_Converter/Sample_Data/ouster/OS-2-128_v2.5.1-rc.1_1024x10_20230419_100425-000.pcap`
- **Companion JSON:** `OS-2-128_v2.5.1-rc.1_1024x10_20230419_100425.json` (`9,775` bytes)
  - `prod_line`: `OS-2-128`, `prod_pn`: `840-104704-A`, `prod_sn`: `992232000303`
  - `build_rev`: `v2.5.1-rc.1`, `lidar_mode`: `1024x10`, `udp_profile_lidar`: `RNG19_RFL8_SIG16_NIR16_DUAL`
- **Packet signature:** `127.0.0.1:7502 -> 127.0.0.1:7502`, UDP payload `33024` bytes, captured `2023-04-19T17:04:26Z`.
- **Provenance:** Official Ouster sample PCAP recording.

### 5. `Urban_Drive_.pcap`
- **Local path:** `Lidar_Converter/Sample_Data/ouster/Urban_Drive_.pcap`
- **Companion JSON:** `Urban_Drive_.json` (`10,810` bytes)
  - `prod_line`: **`OS-0-128`** *(important: earlier manuscript drafts listed this as OS-2-128; the JSON confirms OS-0-128)*
  - `prod_pn`: `860-105000-07`, `prod_sn`: `122323000015`, `build_rev`: `v3.1.0`, `client_version`: `ouster_client 0.11.1c1`
- **Packet signature:** `127.0.0.1:7502 -> 127.0.0.1:7502`, UDP payload `33024` bytes, captured `2024-06-25T23:24:16Z`.
- **Provenance:** Official Ouster *OS0-128 Urban Drive* sample dataset.

### 6. `CarLoop_Velodyne-VLP16.pcap`
- **Local path:** `Lidar_Converter/Sample_Data/Velodyne/CarLoop_Velodyne-VLP16.pcap`
- **Packet signature:** `192.168.1.200:2368 -> 255.255.255.255:2368`, UDP payload `1206` bytes, captured `2018-09-04T22:51:30Z`.
- **Provenance:** Likely from legacy Velodyne / Kitware VeloView public sample captures; renamed locally to `Scenario_Velodyne-Model.pcap`.

### 7. `Drone_Velodyne-HDL32.pcap`
- **Local path:** `Lidar_Converter/Sample_Data/Velodyne/Drone_Velodyne-HDL32.pcap`
- **Packet signature:** `192.168.1.200:2368 -> 255.255.255.255:2368`, UDP payload `1206` bytes, captured `2018-12-05T09:28:13Z`.
- **Provenance:** Likely from legacy Velodyne / Kitware VeloView public sample captures; renamed locally to `Scenario_Velodyne-Model.pcap`.

### 8. `OfficeWalking_Velodyne-VLS128.pcap`
- **Local path:** `Lidar_Converter/Sample_Data/Velodyne/OfficeWalking_Velodyne-VLS128.pcap`
- **Packet signature:** `192.168.1.201:2368 -> 255.255.255.255:2368`, UDP payload `1206` bytes, captured `2019-06-18T10:29:45Z`.
- **Provenance:** Likely from legacy Velodyne / Kitware VeloView public sample captures; renamed locally to `Scenario_Velodyne-Model.pcap`.

### 9. `HAP_CityRoad.lvx2`
- **Local path:** `Lidar_Converter/Sample_Data/Livox/HAP_CityRoad.lvx2`
- **Header metadata:** Magic `b"livox_tech"`, LVX2 version `[2, 0, 0, 0]`, magic `0xac0ea767`, `dev_cnt = 1`, serial number `5CWD2274A1002T1` (Livox HAP).
- **Provenance:** Official Livox Technology HAP sample recording (`城市道路.lvx2` from https://www.livoxtech.com/hap/downloads).
- **Exact URL:** `https://terra-1-g.djicdn.com/65c028cd298f4669a7f0e40e50ba1131/HAP/downloads/%E5%9F%8E%E5%B8%82%E9%81%93%E8%B7%AF.lvx2`
- **License / terms:** Public sample data provided on Livox's official downloads page (no separate license file bundled).
- **Date downloaded:** `2026-12-16`

### 10. `Indoor_sampledata.lvx2`
- **Local path:** `Lidar_Converter/Sample_Data/Livox/Indoor_sampledata.lvx2`
- **Header metadata:** Magic `b"livox_tech"`, LVX2 version `[2, 0, 0, 0]`, magic `0xac0ea767`, `dev_cnt = 1`, serial number `47MDK9DF710030` (Livox Mid-360).
- **Provenance:** Official Livox Technology Mid-360 indoor sample recording (`Indoor_sampledata.lvx2` from https://www.livoxtech.com/mid-360/downloads).
- **Exact URL:** `https://terra-1-g.djicdn.com/65c028cd298f4669a7f0e40e50ba1131/Mid360/Indoor_sampledata.lvx2`
- **License / terms:** Public sample data provided on Livox's official downloads page (no separate license file bundled).
- **Date downloaded:** `2026-12-16`
