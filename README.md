# LiDAR Converter

A vendor-agnostic LiDAR data conversion system that automatically identifies the sensor manufacturer from raw PCAP/LVX2 files and converts the data into standard point cloud formats. The system derives the vendor from six packet- and file-level signals using a weighted scoring mechanism — no manual configuration or prior knowledge of the source sensor is required. Output is written to LAS, LAZ, PCD, BIN (KITTI), or CSV in unreferenced sensor-frame coordinates (metres, no CRS).

## Features

- 🔍 **Automatic Vendor Detection**: Multi-method detection using UDP ports, packet structure, magic bytes, companion files, packet size, and file extension
- 🔄 **Multi-Vendor Support**: Supports Ouster, Velodyne, Hesai, and Livox sensors with a unified conversion pipeline
- 📦 **Multiple Output Formats**: Converts to LAS, LAZ, PCD, BIN (KITTI), and CSV formats (sensor-frame XYZ in metres, no CRS metadata)
- ⚡ **Optimized Processing**: SDK-backed C++ bindings for Ouster/Velodyne and vectorized NumPy decoding for Livox PCAP/LVX2, with configurable `--max-scans` limiting
- 🛠️ **Easy Integration**: Simple Python API and comprehensive CLI for automation
- 🏥 **Health Monitoring**: Built-in health checks and SDK validation
- 📊 **Batch Processing**: Convert multiple files efficiently with progress tracking

## Supported Sensors

- ✅ **Ouster**: Through `ouster-sdk` (requires metadata JSON; see notes below)
- ✅ **Velodyne**: Through `velodyne-decoder` (model selected from filename; see notes below)
- ✅ **Hesai**: Pandar128E3X (protocol `v1.4`) and XT32M1X (protocol `v6.1`, nominal `+15°..-16°` elevation + firing-time correction); other Hesai protocol versions raise `ValueError`
- ✅ **Livox**: HAP and Mid-360 (tested; PCAP `LivoxLidarEthernetPacket` and LVX2 data types `0x01`/`0x02`/`0x03`, `0x00` IMU skipped, `DeviceInfo` extrinsics applied when `extrinsic_enable == 1`). CSV path is also present; LVX1 is not supported (raises `ValueError`).
- 🚧 **RoboSense**: RS-LiDAR-M1, RS-Ruby, RS-Helios (planned)

## Supported Formats

### Input Formats

| Format | Ouster | Velodyne | Livox | Hesai | Notes |
|--------|--------|----------|-------|-------|-------|
| PCAP   | ✅     | ✅       | ✅    | ✅    | Requires metadata JSON for Ouster |
| CSV    | ❌     | ❌       | ✅    | ❌    | Livox Viewer export format |
| LVX    | ❌     | ❌       | ❌    | ❌    | Livox v1 not supported (raises `ValueError`) |
| LVX2   | ❌     | ❌       | ✅    | ❌    | Livox proprietary format v2 |

### Output Formats

| Format | Ouster | Velodyne | Livox | Hesai | Description | Best For |
|--------|--------|----------|-------|-------|-------------|----------|
| **LAS** | ✅ | ✅ | ✅ | ✅ | ASPRS LASer format (uncompressed) | GIS, surveying, general use |
| **LAZ** | ✅ | ✅ | ✅ | ✅ | Compressed LAS format | Storage optimization, archival |
| **PCD** | ✅ | ✅ | ✅ | ✅ | Point Cloud Data (PCL format) | Robotics, ROS, PCL tools |
| **BIN** | ✅ | ✅ | ✅ | ✅ | Binary format (KITTI standard) | Machine learning, autonomous driving |
| **CSV** | ✅ | ✅ | ✅ | ✅ | Comma-separated values | Data analysis, spreadsheets, custom processing |

**Legend:**
- ✅ Fully supported
- 🚧 In progress
- ❌ Not supported

### Format Details

#### LAS (ASPRS Standard)
- Industry-standard format for LiDAR data exchange
- Includes unreferenced sensor-frame coordinates (X, Y, Z in metres, no CRS/EPSG/WKT metadata) and intensity
- Compatible with CloudCompare, PDAL, QGIS, ArcGIS
- File size: ~30-40 MB per million points

#### LAZ (Compressed LAS)
- LASzip-compressed LAS format
- 60-80% smaller than LAS files
- Lossless compression
- Automatic compression using laspy 2.0+ or external laszip tool
- File size: ~10-15 MB per million points

#### PCD (Point Cloud Library)
- Native format for Point Cloud Library (PCL)
- ASCII format for maximum compatibility
- Includes point coordinates and intensity
- Ideal for robotics and ROS applications
- File size: ~60-80 MB per million points

#### BIN (KITTI Format)
- Binary format used by KITTI dataset
- Raw float32 values: [x, y, z, intensity] per point
- Little-endian byte order
- Optimized for machine learning pipelines
- File size: ~16 MB per million points (16 bytes/point)

#### CSV (Comma-Separated Values)
- Human-readable text format
- Header row: x, y, z, intensity
- Easy to import into Excel, pandas, MATLAB
- Good for data analysis and visualization
- File size: ~60-80 MB per million points

## Installation

[![PyPI version](https://img.shields.io/pypi/v/lidar-converter.svg)](https://pypi.org/project/lidar-converter/)
[![Python versions](https://img.shields.io/pypi/pyversions/lidar-converter.svg)](https://pypi.org/project/lidar-converter/)

### Prerequisites

- Python 3.8+
- Microsoft Visual C++ Redistributable 2015-2022 (x64) for Windows

### SDK Notes

| Vendor | Parser / SDK | Status |
|--------|--------------|--------|
| Ouster | `ouster-sdk>=0.15.1` (PyPI, required) | Required C++ SDK bindings (no fallback; raises `RuntimeError` if missing). Requires metadata `.json` (should match capture name; if none matches, uses any `.json` in the same folder). |
| Velodyne | `velodyne-decoder>=3.1.0` (PyPI, required) | Required C++ SDK bindings (no fallback; raises `RuntimeError` if missing). Model taken from filename (`VLP-16`, `VLP-32`, `HDL-32`, `HDL-64`, `VLS-128` substrings), defaults to `VLP-16`; a wrong model raises an error. |
| Hesai | Project-native Python parser (`dpkt` + `struct`) | Supports protocol `v1.4` (Pandar128E3X, hardcoded angle tables copied from Hesai's correction file) and `v6.1` (XT32M1X, nominal elevation + firing-time correction); other versions raise `ValueError`. |
| Livox | Project-native Python/NumPy parser (`dpkt` + `np.frombuffer`) | Decodes PCAP (`LivoxLidarEthernetPacket`) and LVX2 (frame/package walker + `DeviceInfo` extrinsics). LVX1 is not supported (raises `ValueError`). |


### Install from PyPI (Recommended)

```bash
pip install lidar-converter
```

Verify installation:
```bash
lidar-converter health
```

### Install from Source (Alternative)

1. Clone the repository:
```bash
git clone https://github.com/Param-Patel-o5/lidar-multi-convert.git
cd lidar-multi-convert
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies (editable install recommended for development):
```bash
pip install -r requirements.txt
pip install -e .
```

4. Verify installation:
```bash
lidar-converter health
# or: python -m Lidar_Converter.cli health
```

### SDK vs Project-Native Parsers

| Vendor | Conversion backend | Notes |
|--------|-------------------|--------|
| Ouster | **ouster-sdk** (PyPI, required) | Requires metadata `.json` (pass `-c` or name it after the capture). If no name matches, any `.json` in the same folder is used — **warning:** this can pick the wrong sensor calibration when several `.json` files are present. Raises `RuntimeError` if `ouster-sdk` is missing. |
| Velodyne | **velodyne-decoder** (PyPI, required) | Model is taken from filename substrings (`VLP-16`, `VLP-32`, `HDL-32`, `HDL-64`, `VLS-128`) and defaults to `VLP-16`; a wrong model raises an error. Raises `RuntimeError` if `velodyne-decoder` is missing. |
| Livox | **dpkt** + **NumPy** (PCAP) / frame walker + **NumPy** (LVX2) | Project-native parsers (HAP and Mid-360 tested). Applies `DeviceInfo` extrinsics (`roll, pitch, yaw` in degrees via `Rz(yaw) @ Ry(pitch) @ Rx(roll)`, `x, y, z` in cm `/ 100.0` → metres) when `extrinsic_enable == 1`. LVX1 is not supported (raises `ValueError`). |
| Hesai | **dpkt** + `struct` | Project-native parser. Dispatches on protocol version: `v1.4` (Pandar128E3X, hardcoded angle tables copied from Hesai's correction file) and `v6.1` (XT32M1X, nominal `+15°..-16°` elevation + firing-time correction); other versions raise `ValueError`. Dual-return packets emit every non-zero return with no return label. |

### Coordinate Reference, Point Filtering, and Limitations

- **Coordinate Frame**: All outputs store **unreferenced sensor-frame coordinates in metres** (no CRS, EPSG, or WKT metadata is written).
- **Intensity**: Stored as a raw `uint16` cast in LAS/LAZ with **no per-vendor rescaling**.
- **No-Return Filtering**: Only true no-return points (`raw distance == 0`, or local `(x, y, z) == (0, 0, 0)` before extrinsics) are dropped.
- **Limitations**:
  - **No reference-decoder validation**: Point-by-point comparison against compiled Hesai C++ SDK / PandarView or headless Livox SDK2 / Livox Viewer CLI has not been performed.
  - **LVX1 unsupported**: Only LVX2 is supported; LVX1 files raise `ValueError("LVX1 is not supported in this version")`.
  - **Hesai protocol scope & returns**: Only protocol `v1.4` (Pandar128E3X, hardcoded angle tables copied from Hesai's correction file) and `v6.1` (XT32M1X) are implemented; other Hesai protocol versions raise `ValueError`. Dual-return packets emit every non-zero return with no return label.
  - **Ouster JSON fallback warning**: If no metadata JSON matches the capture name (and `-c` is not given), any `.json` file in the same folder is used, which can select the wrong sensor calibration when several are present.
  - **Velodyne filename dependency**: Model selection checks filename substrings (`VLP-16`, `VLP-32`, `HDL-32`, `HDL-64`, `VLS-128`) and defaults to `VLP-16`; a wrong model raises an error from `velodyne-decoder`.

GitHub source repo: **[github.com/Param-Patel-o5/lidar-multi-convert](https://github.com/Param-Patel-o5/lidar-multi-convert)** (PyPI package name remains `lidar-converter`).

Run `lidar-converter health` to confirm which backend each wrapper is using on your machine.

## Quick Start

### Automatic Conversion (Any Supported Vendor)

```python
from Lidar_Converter.converter import LiDARConverter

# Initialize converter
converter = LiDARConverter()

# Automatic vendor detection and conversion to LAS
result = converter.convert(
    input_path="data.pcap",
    output_path="output.las",
    max_scans=1000  # Optional: limit for faster processing
)

if result["success"]:
    print(f"Converted {result['points_converted']} points from {result['vendor']}")
else:
    print(f"Error: {result['message']}")
```

### Converting to Different Output Formats

**Note**: Output format is automatically detected from the file extension! No need to specify `output_format` parameter.

```python
from Lidar_Converter.converter import LiDARConverter

converter = LiDARConverter()

# Format is auto-detected from file extension
# Convert to LAZ (compressed LAS)
result = converter.convert(
    input_path="data.pcap",
    output_path="output.laz"  # .laz extension → LAZ format
)

# Convert to PCD (Point Cloud Library format)
result = converter.convert(
    input_path="data.pcap",
    output_path="output.pcd",  # .pcd extension → PCD format
    preserve_intensity=True  # Include intensity values
)

# Convert to BIN (KITTI format for ML)
result = converter.convert(
    input_path="data.pcap",
    output_path="output.bin"  # .bin extension → BIN format
)

# Convert to CSV (for data analysis)
result = converter.convert(
    input_path="data.pcap",
    output_path="output.csv",  # .csv extension → CSV format
    preserve_intensity=True
)
```

### Format-Specific Use Cases

```python
# For GIS and surveying (compressed storage)
converter.convert("scan.pcap", "survey_data.laz")  # Auto-detects LAZ format

# For robotics and ROS applications
converter.convert("scan.pcap", "robot_scan.pcd")  # Auto-detects PCD format

# For machine learning training (KITTI format)
converter.convert("scan.pcap", "training_data.bin")  # Auto-detects BIN format

# For data analysis in Python/Excel
converter.convert("scan.pcap", "analysis.csv")  # Auto-detects CSV format
```

### Command Line Usage

```bash
# Check system health (use --output-format json on Windows if Rich tables error on Unicode)
lidar-converter --output-format json health

# Detect vendor automatically
lidar-converter --output-format json detect data.pcap

# Convert - format auto-detected from file extension (no --format flag needed!)
lidar-converter convert data.pcap -o output.las --max-scans 10
lidar-converter convert data.pcap -o output.laz --max-scans 10
lidar-converter convert data.pcap -o output.pcd --max-scans 10
lidar-converter convert data.pcap -o output.bin --max-scans 10
lidar-converter convert data.pcap -o output.csv --max-scans 10

# Or explicitly specify format (optional)
lidar-converter convert data.pcap -o output.laz --format laz --max-scans 10

# Batch convert multiple files
lidar-converter batch ./data_dir -o ./output_dir --max-scans 10

# Convert with validation
lidar-converter convert data.pcap -o output.las --max-scans 10 --validate
```

## Project Structure

```
lidar-converter/   # PyPI name; clone: lidar-multi-convert
├── pyproject.toml           # Package metadata and tool config
├── requirements.txt         # Runtime deps (mirrors pyproject)
├── README.md
├── TESTING_GUIDE.md         # Manual CLI checks, SDK notes, Windows/Rich notes
├── Lidar_Converter/         # Main package
│   ├── __init__.py
│   ├── cli.py               # Command line interface
│   ├── converter.py         # Main conversion orchestrator
│   ├── detector.py          # Multi-method vendor detection
│   ├── CLI_README.md        # CLI reference (accurate for current argparse CLI)
│   └── Wrappers/            # Vendor-specific wrappers
│       ├── base_wrapper.py
│       ├── ouster_wrapper.py
│       ├── velodyne_wrapper.py
│       ├── livox_wrapper.py
│       ├── hesai_wrapper.py
│       └── README.md
└── .gitignore
```

## Performance & Evaluation

Benchmark and detection results are produced by [`evaluation/`](evaluation/) and published in [`evaluation/results/`](evaluation/results/).

### Reproducing the Evaluation

```bash
# Full evaluation: specs, 13-file detection, 13-file slice checks, and 6-path throughput benchmarks
python evaluation/run_final_evaluation.py --sample-dir Lidar_Converter/Sample_Data --output-dir Lidar_Converter/Output --reps 5

# Detection ablation study across all 9 signal configurations (13 files)
python evaluation/run_detection_ablation.py --sample-dir Lidar_Converter/Sample_Data --output-dir Lidar_Converter/Output
```

### Scan Limiting (`--max-scans`)

What `--max-scans` counts depends on the vendor:

| Vendor | What `max_scans` counts |
|--------|-------------------------|
| **Ouster** | 360° scan rotations |
| **Velodyne** | 360° scan rotations |
| **Hesai** | Valid UDP packets (`valid_packet_count >= max_scans`) |
| **Livox** | `100,000`-point units (`max_points = max_scans * 100,000`) |

```bash
# Process a small slice (fast preview)
lidar-converter convert data.pcap -o output.las --max-scans 10

# Process full file (omit --max-scans)
lidar-converter convert data.pcap -o output.las
```

## Running the tests

Install the optional development dependencies and run `pytest`:

```bash
pip install -e ".[dev]"
pytest tests -v
pytest tests --cov=Lidar_Converter --cov-report=term-missing
```

All synthetic regression tests run without `Sample_Data`; tests under `tests/test_sample_data.py` automatically skip when `Lidar_Converter/Sample_Data/` is absent.

## Development

See **`TESTING_GUIDE.md`** for manual `detect` / `convert` command examples (all output formats), SDK notes, and Windows console tips.

Quick checks:

```bash
lidar-converter --output-format json health
lidar-converter --output-format json detect sample.pcap
lidar-converter convert sample.pcap -o out.las --max-scans 100
```

## Contributing

Contributions are welcome, particularly for new vendor support or additional output formats. To contribute:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes with a descriptive message
4. Push to the branch and open a Pull Request

For vendor additions, the `base_wrapper.py` interface defines the methods a new wrapper must implement. See `Wrappers/README.md` for details.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Ouster SDK](https://github.com/ouster-lidar/ouster-sdk) for Ouster PCAP decoding and point cloud extraction
- [velodyne-decoder](https://github.com/valgur/velodyne-decoder) for Velodyne PCAP parsing
- [dpkt](https://github.com/kbandla/dpkt) for packet-level parsing of Hesai and Livox captures
- [LASpy](https://github.com/laspy/laspy) for LAS/LAZ file writing
- [CloudCompare](https://www.cloudcompare.org/) for point cloud visualisation and output validation
- [PDAL](https://pdal.io/) for downstream processing compatibility reference

## Vendor Detection Methods

The system uses multiple detection methods with weighted confidence scoring:

- **UDP Port Detection** (weight: 3.5): Analyzes destination ports in the **first 10 packets** — Ouster: 7502/7503, Velodyne: 2368, Hesai: 2368 (shared with Velodyne, resolved by other signals), Livox: 57000
- **Packet Structure** (weight: 3.0): Checks structural signatures in the UDP payload of the **first 10 packets** (Ouster: 0x0001, Velodyne: 0xFFEE, Hesai: 0xEEFF). Because only the first 10 packets are sampled for port and structure, **a capture mixing multiple vendors may be misclassified**.
- **Magic Bytes** (weight: 3.0): File-level header byte signatures
- **Companion Files** (weight: 2.5): Presence of required metadata files (e.g., Ouster JSON)
- **Packet Size** (weight: 2.0): UDP payload size patterns — Velodyne: exactly 1206 bytes, Hesai: 1000–1300 bytes range. Note: Velodyne's 1206 bytes falls within Hesai's range, so this signal alone is insufficient for this vendor pair
- **File Extension** (weight: 0.5): File extension hints (.lvx2 for Livox, .pcap for others)

Minimum confidence threshold: raw score `>= 2.0` (`min(raw_score / 14.5, 1.0) >= 13.79%`, reported as ~14%). Detection and ablation results are produced by [`evaluation/`](evaluation/) and published in [`evaluation/results/`](evaluation/results/).

## Roadmap

- [x] ~~Add Velodyne sensor support (through `velodyne-decoder`)~~
- [x] ~~Add Livox sensor support (HAP and Mid-360 tested)~~
- [x] ~~Implement LAZ compression~~
- [x] ~~Add PCD, BIN, and CSV output formats~~
- [x] ~~Add Hesai sensor support (Pandar128E3X protocol `v1.4` and XT32M1X protocol `v6.1`)~~
- [x] ~~Enable LAZ compression for all vendors (lazrs)~~
- [ ] Add RoboSense sensor support (RS-LiDAR-M1, RS-Ruby, RS-Helios)
- [ ] Add binary PCD format support
- [ ] Add E57 format support
- [ ] Create Docker container
- [ ] Add CI/CD pipeline (optional)
- [ ] Performance optimizations (parallel processing)
- [ ] Web interface for conversion
