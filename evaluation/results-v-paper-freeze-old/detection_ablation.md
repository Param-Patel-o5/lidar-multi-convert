# Vendor Detection Ablation Study (`v-paper-freeze`)

## Threshold & Maximum Score Handling

- **Threshold rule (`detector.py` line 293):** Positive detection requires raw `best_score >= 2.0`.
- **Maximum score handling:** Because `detector.py` thresholds on the **raw** score (`>= 2.0`) rather than normalized confidence, removing a signal leaves the raw `2.0` cutoff unchanged (equivalent to keeping the `14.5` denominator fixed for normalization). Consequently, `extension_only` (max possible raw score `0.5 < 2.0`) cannot pass the threshold for any file.

## Summary by Configuration (13 Files)

| Configuration | Correct | Wrong | Undetected | Min Margin | Max Margin |
|---|---:|---:|---:|---:|---:|
| `all_6_signals` | 13 | 0 | 0 | 3.25 | 8.00 |
| `minus_extension` | 13 | 0 | 0 | 3.00 | 8.00 |
| `minus_magic_bytes` | 10 | 0 | 3 | 0.25 | 8.00 |
| `minus_companion_files` | 13 | 0 | 0 | 3.25 | 5.50 |
| `minus_udp_port` | 13 | 0 | 0 | 1.97 | 5.25 |
| `minus_packet_structure` | 13 | 0 | 0 | 0.25 | 8.00 |
| `minus_packet_size` | 13 | 0 | 0 | 3.25 | 6.00 |
| `extension_only` | 0 | 0 | 13 | 0.00 | 0.25 |
| `magic_bytes_only` | 3 | 0 | 10 | 0.00 | 3.00 |

## Per-File Winner-Minus-Runner-Up Raw Score Margin

*(Format: `margin` if detected correctly, or `UNDETECTED (margin)` if `top_score < 2.0`.)*

| File | `all_6_signals` | `minus_extension` | `minus_magic_bytes` | `minus_companion_files` | `minus_udp_port` | `minus_packet_structure` | `minus_packet_size` | `extension_only` | `magic_bytes_only` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hesai_BusyRoad.pcap` | 3.25 | 3.00 | 3.25 | 3.25 | 3.25 | 0.25 | 3.25 | UNDET (0.25) | UNDET (0.00) |
| `hesai_YEG3D_Zone1.pcap` | 5.25 | 5.00 | 5.25 | 5.25 | 5.25 | 2.25 | 3.25 | UNDET (0.25) | UNDET (0.00) |
| `hesai_YEG3D_Zone4.pcap` | 5.25 | 5.00 | 5.25 | 5.25 | 5.25 | 2.25 | 3.25 | UNDET (0.25) | UNDET (0.00) |
| `hesai_YEG3D_Zone7.pcap` | 5.25 | 5.00 | 5.25 | 5.25 | 5.25 | 2.25 | 3.25 | UNDET (0.25) | UNDET (0.00) |
| `HAP_CityRoad.lvx2` | 3.25 | 3.00 | UNDET (0.25) | 3.25 | 3.25 | 3.25 | 3.25 | UNDET (0.25) | 3.00 |
| `Indoor_sampledata.lvx2` | 3.25 | 3.00 | UNDET (0.25) | 3.25 | 3.25 | 3.25 | 3.25 | UNDET (0.25) | 3.00 |
| `Outdoor_sampledata.lvx2` | 3.25 | 3.00 | UNDET (0.25) | 3.25 | 3.25 | 3.25 | 3.25 | UNDET (0.25) | 3.00 |
| `StaticCarIntersection_Livox-HAP.pcap` | 5.50 | 5.50 | 5.50 | 5.50 | 2.00 | 5.50 | 3.50 | UNDET (0.00) | UNDET (0.00) |
| `OS-2-128_v2.5.1-rc.1_1024x10_20230419_100425-000.pcap` | 5.47 | 5.22 | 5.47 | 5.47 | 1.97 | 5.47 | 3.75 | UNDET (0.25) | UNDET (0.00) |
| `Urban_Drive_.pcap` | 8.00 | 8.00 | 8.00 | 5.50 | 4.50 | 8.00 | 6.00 | UNDET (0.00) | UNDET (0.00) |
| `CarLoop_Velodyne-VLP16.pcap` | 3.25 | 3.00 | 3.25 | 3.25 | 3.25 | 0.25 | 3.25 | UNDET (0.25) | UNDET (0.00) |
| `Drone_Velodyne-HDL32.pcap` | 3.25 | 3.00 | 3.25 | 3.25 | 3.25 | 0.25 | 3.25 | UNDET (0.25) | UNDET (0.00) |
| `OfficeWalking_Velodyne-VLS128.pcap` | 3.25 | 3.00 | 3.25 | 3.25 | 3.25 | 0.25 | 3.25 | UNDET (0.25) | UNDET (0.00) |
