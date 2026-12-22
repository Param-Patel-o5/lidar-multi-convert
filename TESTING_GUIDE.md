# Testing and validation

## Source repository

Canonical GitHub project: **[Param-Patel-o5/lidar-multi-convert](https://github.com/Param-Patel-o5/lidar-multi-convert)**  
PyPI package name remains **`lidar-converter`** (install: `pip install lidar-converter`).

## Health check

Global flags go **before** the subcommand:

```bash
lidar-converter --log-level ERROR --output-format json health
```

On Windows, if Rich tables error on Unicode, keep `--output-format json`.

## Vendor SDKs and Project-Native Parsers

| Vendor | Backend | `pip install` / Requirement |
|--------|---------|-----------------------------|
| **Ouster** | **`ouster-sdk>=0.15.1`** | Required dependency (no `ouster-cli` fallback; raises `RuntimeError` if missing). Needs companion `.json` metadata. |
| **Velodyne** | **`velodyne-decoder>=3.1.0`** | Required dependency (no `dpkt` fallback; raises `RuntimeError` if missing). Model auto-detected from filename (`VLP-16` default). |
| **Livox** | **Project-native `dpkt` + `np.frombuffer`** (PCAP) / **frame walker + `np.frombuffer`** (LVX2) | Uses `dpkt` and `numpy` (both required dependencies). LVX2 applies `DeviceInfo` extrinsics (`roll, pitch, yaw` in deg, `x, y, z` in cm `/ 100.0` → m) when `extrinsic_enable == 1`. **LVX1 is not supported** (raises `ValueError`). |
| **Hesai** | **Project-native `dpkt` + `struct`** | Uses `dpkt` (required dependency). Supports protocol `v1.4` (Pandar128E3X, hardcoded angle tables copied from Hesai's correction file) and `v6.1` (XT32M1X, nominal `+15°..-16°` elevation + firing-time correction); other versions raise `ValueError`. Dual-return packets emit every non-zero return with no return label. |

### Output Semantics & Limitations

- **Coordinate frame**: All outputs contain **unreferenced sensor-frame coordinates in metres** (no CRS, EPSG, or WKT metadata).
- **Point filtering**: Only true no-return points (`raw distance == 0`, or local `(x, y, z) == (0, 0, 0)` before extrinsics) are dropped.
- **No reference-decoder validation**: Point-by-point validation against external vendor tools (Hesai C++ SDK / PandarView, Livox SDK2 / Livox Viewer) has not been performed.
- **`--max-scans` units**: Ouster & Velodyne count 360° scan rotations; Hesai counts valid UDP packets; Livox counts `100,000`-point units (`max_points = max_scans * 100,000`).

## Reproducing `v-paper-freeze` Evaluation & Ablation

```bash
python evaluation/run_final_evaluation.py --sample-dir Lidar_Converter/Sample_Data --output-dir Lidar_Converter/Output --reps 5
python evaluation/run_detection_ablation.py --sample-dir Lidar_Converter/Sample_Data --output-dir Lidar_Converter/Output
```

Reference outputs are archived in `evaluation/results/` (`final_eval_report.md`, `final_eval_timings.csv`, `detection_ablation.md`, `detection_ablation.csv`).

## Manual CLI checks (sample PCAPs)

Adjust paths to your machine. Examples use **`--max-scans 5`** (for Hesai, `--max-scans 600` packets; raise or omit for full files).  
Ouster needs metadata: use the JSON next to the PCAP or `-c` to the JSON path.

### Velodyne (VLP-16 sample)

```bash
python -m Lidar_Converter.cli --output-format json detect "Lidar_Converter/Sample_Data/Velodyne/CarLoop_Velodyne-VLP16.pcap"

python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/Velodyne/CarLoop_Velodyne-VLP16.pcap" -o manual_convert_out/velodyne/out.las  --max-scans 5
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/Velodyne/CarLoop_Velodyne-VLP16.pcap" -o manual_convert_out/velodyne/out.laz --max-scans 5
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/Velodyne/CarLoop_Velodyne-VLP16.pcap" -o manual_convert_out/velodyne/out.pcd --max-scans 5
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/Velodyne/CarLoop_Velodyne-VLP16.pcap" -o manual_convert_out/velodyne/out.bin --max-scans 5
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/Velodyne/CarLoop_Velodyne-VLP16.pcap" -o manual_convert_out/velodyne/out.csv --max-scans 5
```

### Hesai

```bash
python -m Lidar_Converter.cli --output-format json detect "Lidar_Converter/Sample_Data/hesai/hesai_BusyRoad.pcap"

python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/hesai/hesai_BusyRoad.pcap" -o manual_convert_out/hesai/out.las  --max-scans 600
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/hesai/hesai_BusyRoad.pcap" -o manual_convert_out/hesai/out.laz --max-scans 600
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/hesai/hesai_BusyRoad.pcap" -o manual_convert_out/hesai/out.pcd --max-scans 600
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/hesai/hesai_BusyRoad.pcap" -o manual_convert_out/hesai/out.bin --max-scans 600
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/hesai/hesai_BusyRoad.pcap" -o manual_convert_out/hesai/out.csv --max-scans 600
```

### Livox

```bash
python -m Lidar_Converter.cli --output-format json detect "Lidar_Converter/Sample_Data/Livox/StaticCarIntersection_Livox-HAP.pcap"

python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/Livox/StaticCarIntersection_Livox-HAP.pcap" -o manual_convert_out/livox/out.las  --max-scans 2
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/Livox/StaticCarIntersection_Livox-HAP.pcap" -o manual_convert_out/livox/out.laz --max-scans 2
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/Livox/StaticCarIntersection_Livox-HAP.pcap" -o manual_convert_out/livox/out.pcd --max-scans 2
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/Livox/StaticCarIntersection_Livox-HAP.pcap" -o manual_convert_out/livox/out.bin --max-scans 2
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/Livox/StaticCarIntersection_Livox-HAP.pcap" -o manual_convert_out/livox/out.csv --max-scans 2
```

### Ouster (metadata JSON required)

```bash
python -m Lidar_Converter.cli --output-format json detect "Lidar_Converter/Sample_Data/ouster/Urban_Drive_.pcap"

python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/ouster/Urban_Drive_.pcap" -o manual_convert_out/ouster/out.las  -c "Lidar_Converter/Sample_Data/ouster/Urban_Drive_.json" --max-scans 2
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/ouster/Urban_Drive_.pcap" -o manual_convert_out/ouster/out.laz -c "Lidar_Converter/Sample_Data/ouster/Urban_Drive_.json" --max-scans 2
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/ouster/Urban_Drive_.pcap" -o manual_convert_out/ouster/out.pcd -c "Lidar_Converter/Sample_Data/ouster/Urban_Drive_.json" --max-scans 2
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/ouster/Urban_Drive_.pcap" -o manual_convert_out/ouster/out.bin -c "Lidar_Converter/Sample_Data/ouster/Urban_Drive_.json" --max-scans 2
python -m Lidar_Converter.cli convert "Lidar_Converter/Sample_Data/ouster/Urban_Drive_.pcap" -o manual_convert_out/ouster/out.csv -c "Lidar_Converter/Sample_Data/ouster/Urban_Drive_.json" --max-scans 2
```

Use `--output-format json` on `convert` to print `points_converted`, `conversion_time`, and `detection_confidence` for metrics.

## Ignored output folders

Add local conversion output dirs (e.g. `manual_convert_out/`) to `.gitignore` so large files are not committed.
