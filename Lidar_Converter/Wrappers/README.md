# Vendor Wrapper Modules

This directory contains vendor-specific wrappers that provide a unified interface for LiDAR conversion across different manufacturers.

## Architecture

All vendor wrappers follow the same architecture pattern:

```
BaseVendorWrapper (abstract base class)
    ├── OusterWrapper ✅ (implemented - ouster-sdk, required)
    ├── VelodyneWrapper ✅ (implemented - velodyne-decoder, required)
    ├── HesaiWrapper ✅ (implemented - project-native dpkt + struct parser)
    ├── LivoxWrapper ✅ (implemented - project-native dpkt/LVX2 NumPy parser)
    ├── RIEGLWrapper (planned)
    └── SICKWrapper (planned)
```

## Design Principles

1. **Unified Interface**: All wrappers implement the same abstract methods
2. **Abstraction**: Vendor-specific details are hidden from converter.py
3. **Robustness**: Comprehensive error handling and validation
4. **Extensibility**: Easy to add new vendors following the same pattern
5. **Documentation**: Clear docstrings and usage examples

## Usage

### Basic Usage

```python
from Lidar_Converter.Wrappers import OusterWrapper, VelodyneWrapper, HesaiWrapper, LivoxWrapper

# Ouster conversion (requires ouster-sdk; no fallback)
ouster_wrapper = OusterWrapper()
if ouster_wrapper.sdk_available:
    result = ouster_wrapper.convert_to_las(
        input_path="ouster_data.pcap",
        output_path="output.las",
        calibration_file="metadata.json"  # Required for Ouster
    )

# Velodyne conversion (requires velodyne-decoder; no fallback)
velodyne_wrapper = VelodyneWrapper()
if velodyne_wrapper.sdk_available:
    result = velodyne_wrapper.convert_to_las(
        input_path="velodyne_data.pcap",
        output_path="output.las",
        sensor_model="VLP-16"  # Optional, auto-detected from filename
    )

# Check results
if result["success"]:
    print(f"Converted {result['points_converted']} points")
    print(f"Time: {result['conversion_time']:.2f}s")
    print(f"Vendor: {result.get('vendor', 'unknown')}")
else:
    print(f"Error: {result['error']}")
```

### Integration with converter.py

```python
from Lidar_Converter.converter import LiDARConverter
from Lidar_Converter.detector import VendorDetector
from Lidar_Converter.Wrappers import OusterWrapper, VelodyneWrapper

# Automatic vendor detection and conversion
converter = LiDARConverter()
result = converter.convert("file.pcap", "output.las")

# Manual wrapper usage
detector = VendorDetector()
detection_result = detector.detect_vendor("file.pcap")

if detection_result["success"]:
    vendor = detection_result["vendor_name"]
    
    if vendor == "ouster":
        wrapper = OusterWrapper()
    elif vendor == "velodyne":
        wrapper = VelodyneWrapper()
    
    if wrapper.sdk_available:
        result = wrapper.convert_to_las("file.pcap", "output.las")
```

## Wrapper Interface

All wrappers must implement:

- `get_vendor_name()` → str
- `validate_sdk_installation()` → dict
- `convert_to_las(input_path, output_path, **kwargs)` → dict
- `convert(input_path, output_format, output_path, **kwargs)` → dict
- `get_vendor_info()` → dict
- `validate_conversion(input_path, output_path)` → bool

## Adding New Vendors

To add a new vendor wrapper:

1. Create `{vendor}_wrapper.py` in this directory
2. Inherit from `BaseVendorWrapper`
3. Implement all abstract methods
4. Follow the same error handling and logging patterns
5. Add to `__init__.py` exports
6. Document vendor-specific requirements

See `ouster_wrapper.py` and `velodyne_wrapper.py` as reference implementations.

## Current Implementations

All wrappers output **unreferenced sensor-frame coordinates in metres** (no CRS/EPSG/WKT metadata) and drop only true no-return points (`raw distance == 0`, or local `(x, y, z) == (0, 0, 0)` before extrinsics). No reference-decoder validation against external vendor tools has been performed.

### OusterWrapper
- **SDK**: Requires `ouster-sdk>=0.15.1` (no `ouster-cli` fallback; raises `RuntimeError` if missing)
- **Requirements**: Companion `.json` metadata file
- **Sensors**: OS-0, OS-1, OS-2, OS-Dome series (16/32/64/128 channels)
- **`max_scans`**: Counts 360° scan rotations

### VelodyneWrapper  
- **SDK**: Requires `velodyne-decoder>=3.1.0` (no `dpkt` fallback; raises `RuntimeError` if missing)
- **Requirements**: Only PCAP file needed; model auto-detected from filename (`VLP-16` default)
- **Sensors**: VLP-16, VLP-32C, HDL-32E, HDL-64E, VLS-128
- **`max_scans`**: Counts 360° scan rotations

### HesaiWrapper
- **Parser**: Project-native `dpkt` + `struct` parser
- **Supported protocols**: `v1.4` (Pandar128E3X, hardcoded angle tables copied from Hesai's correction file) and `v6.1` (XT32M1X, 32 channels, nominal `+15°..-16°` elevation + firing-time correction); other protocol versions raise `ValueError`. Dual-return packets emit every non-zero return with no return label.
- **`max_scans`**: Counts valid UDP packets (`valid_packet_count >= max_scans`)

### LivoxWrapper
- **Parser**: Project-native `dpkt` + `np.frombuffer` (PCAP `LivoxLidarEthernetPacket`) and frame/package walker + `np.frombuffer` (LVX2). CSV path is also present; LVX1 is not supported (raises `ValueError`).
- **Extrinsics**: LVX2 applies `DeviceInfo` extrinsics when `extrinsic_enable == 1` (`roll, pitch, yaw` in degrees via `Rz(yaw) @ Ry(pitch) @ Rx(roll)`, `x, y, z` in cm `/ 100.0` → metres)
- **`max_scans`**: Counts `100,000`-point units (`max_points = max_scans * 100,000`)

