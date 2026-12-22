# Changelog

All notable changes to `lidar-converter` are documented in this file.

## [0.3.0] - 2026-12-22

> **Important:** Point cloud outputs produced by `0.2.0` (and earlier releases) for **Hesai** and **Livox** sensors should **not** be reused; re-convert from the raw PCAP/LVX2 files using `0.3.0`.

### Fixed
- **Hesai X/Y axis convention (`e736e12`)**: Point clouds previously had X and Y swapped (mirror image) relative to the official Hesai SDK (`pandarGeneral_internal.cc`). Updated `_polar_to_cartesian` so azimuth `0°` points along `+Y` and increases clockwise toward `+X`.
- **Hesai Pandar128 silent drops (`121c829`)**: Removed hidden reflectivity (`< 5`) and near-range filtering so low-reflectivity and near-range returns are preserved.
- **Hesai XT32M1X decoding (`121c829`)**: Added protocol `v6.1` decoding (`_parse_xt_v6_1_packet`) using the 4-byte channel stride (`uint16 dist, uint8 refl, uint8 conf`), nominal `+15°..-16°` elevation map, and firing-time correction.
- **Livox PCAP header offset (`1b49ea0`)**: Fixed parsing of the 36-byte `LivoxLidarEthernetPacket` header and decoded points strictly by `dot_num` and `data_type` (`0x01`, `0x02`, `0x03`; `0x00` IMU skipped).
- **Livox LVX2 decoding and extrinsics (`da93bce`, `1ba4031`)**: Replaced byte-scanning with spec-compliant frame/package walking and applied `DeviceInfo` extrinsics when `extrinsic_enable == 1` (`Rz(yaw) @ Ry(pitch) @ Rx(roll)` in degrees, translation in centimetres converted to metres).

### Removed
- **LVX1 support (`1fc74f0`)**: Removed the untested LVX1 decoder and unreachable pre-fix LVX2 branch; LVX1 files now raise `ValueError("LVX1 is not supported in this version")`.
- **Fallback decoders (`37bbb13`, `d24c886`)**: Removed the Velodyne `dpkt` fallback and `ouster-cli` subprocess fallback. `ouster-sdk` and `velodyne-decoder` are now required dependencies.
- **Broken `test` CLI subcommand (`d5c96e3`)**: Removed `test` / `cmd_test` / `test_pipeline` (which called a non-existent `wrapper.test_conversion` method).

### Changed
- **Point filtering (`121c829`)**: Only true no-return points (`raw distance == 0`, or local `(x, y, z) == (0, 0, 0)` before extrinsics) are dropped.
- **Coordinate frame documentation & metadata**: All outputs store **unreferenced sensor-frame coordinates in metres** (no CRS/EPSG/WKT metadata).
- **CLI `--version` flag**: Added `lidar-converter --version`.
