"""Regression tests. Inputs are synthetic and built from vendor specifications; they guard against changes and are not independent validation of the decoders."""

import struct
from pathlib import Path

import numpy as np
import pytest

from Lidar_Converter.Wrappers import hesai_wrapper, livox_wrapper, ouster_wrapper, velodyne_wrapper


def _build_pandar128_v14_packet(azimuth_deg: float, ch0_dist_raw: int, ch0_refl: int) -> bytes:
    """Build a synthetic Hesai Pandar128E3X protocol v1.4 packet (861 B, 2 blocks x 128 ch)."""
    header = bytes([0xEE, 0xFF, 1, 4, 0, 0, 128, 2, 0, 4, 0, 0])  # dis_unit = 4 mm
    blocks = bytearray()
    for blk in range(2):
        blocks += struct.pack("<H", round(azimuth_deg * 100))
        for ch in range(128):
            if blk == 0 and ch == 0:
                blocks += struct.pack("<HB", ch0_dist_raw, ch0_refl)
            else:
                blocks += struct.pack("<HB", 0, 0)  # no-return
    tail = b"\x00" * 77  # 17B safety + 56B tail + 4B CRC
    return header + bytes(blocks) + tail


def _build_xt32m1x_v61_packet(
    azimuth_deg: float, spin_speed_rpm: int, ch0_dist_raw: int, ch0_refl: int
) -> bytes:
    """Build a synthetic Hesai XT32M1X protocol v6.1 packet (12B hdr + 8*(2+32*4)B body + 28B tail)."""
    header = bytes([0xEE, 0xFF, 6, 1, 0, 0, 32, 8, 0, 4, 0, 0])  # dis_unit = 4 mm
    blocks = bytearray()
    for blk in range(8):
        blocks += struct.pack("<H", round(azimuth_deg * 100))
        for ch in range(32):
            if blk == 0 and ch == 0:
                blocks += struct.pack("<HBB", ch0_dist_raw, ch0_refl, 0)
            else:
                blocks += struct.pack("<HBB", 0, 0, 0)  # no-return
    tail = b"\x00" * 11 + struct.pack("<H", spin_speed_rpm) + b"\x00" * 15
    return header + bytes(blocks) + tail


def _build_livox_sdk2_packet(data_type: int, dot_num: int, data_bytes: bytes) -> bytes:
    """Build a 36-byte LivoxLidarEthernetPacket header + payload."""
    total_len = 36 + len(data_bytes)
    hdr = struct.pack("<BHHHHBBB", 0, total_len, 0, dot_num, 0, 0, data_type, 0) + b"\x00" * 24
    assert len(hdr) == 36
    return hdr + data_bytes


def test_hesai_pandar128_v14_hand_verified() -> None:
    # Block azimuth = 21.42 deg, dist_raw = 250 * 4 mm = 1.000 m, ch 0 (el=14.436, az_off=3.257)
    # Hand-computed (x=d*cos(el)*sin(az), y=d*cos(el)*cos(az), z=d*sin(el)):
    # (0.404320, 0.879986, 0.249298), reflectivity = 180
    payload = _build_pandar128_v14_packet(azimuth_deg=21.42, ch0_dist_raw=250, ch0_refl=180)
    assert len(payload) == 861

    w = hesai_wrapper.HesaiWrapper()
    pts = w._parse_hesai_packet(payload, sensor_model="Pandar128E3X")
    assert pts is not None
    # Only 1 valid point; all other 255 zero-distance channels must be dropped
    assert pts.shape == (1, 4)
    np.testing.assert_allclose(pts[0, :3], [0.404320, 0.879986, 0.249298], atol=1e-4)
    assert pts[0, 3] == pytest.approx(180.0)


def test_hesai_xt32m1x_v61_hand_verified() -> None:
    # Block azimuth = 90.00 deg, spin_speed = 600 RPM, ch 0 (el=+15.0, firetime_us=0.368 -> +0.0013248 deg)
    # dist_raw = 2500 * 4 mm = 10.000 m
    # Hand-computed: (9.659258, -0.000223, 2.588190), reflectivity = 95
    payload = _build_xt32m1x_v61_packet(
        azimuth_deg=90.00, spin_speed_rpm=600, ch0_dist_raw=2500, ch0_refl=95
    )
    w = hesai_wrapper.HesaiWrapper()
    pts = w._parse_hesai_packet(payload, sensor_model="PandarXT-32")
    assert pts is not None
    assert pts.shape == (1, 4)
    np.testing.assert_allclose(pts[0, :3], [9.659258, -0.000223, 2.588190], atol=1e-4)
    assert pts[0, 3] == pytest.approx(95.0)


def test_hesai_unsupported_protocol_raises() -> None:
    payload = bytes([0xEE, 0xFF, 4, 3, 0, 0, 40, 10, 0, 4, 0, 0]) + b"\x00" * 1200
    w = hesai_wrapper.HesaiWrapper()
    with pytest.raises(ValueError, match="Unsupported Hesai packet protocol version 4.3"):
        w._parse_hesai_packet(payload, sensor_model="Pandar40P")


def test_livox_pcap_datatypes_and_no_return() -> None:
    w = livox_wrapper.LivoxWrapper()

    # 0x01 CartesianHigh (14 B/pt, mm): 1 valid point + 1 no-return (0, 0, 0)
    d1 = struct.pack("<iiiBB", 1000, -2000, 3500, 120, 0) + struct.pack("<iiiBB", 0, 0, 0, 55, 0)
    pts1 = w._parse_livox_packet(_build_livox_sdk2_packet(0x01, 2, d1), preserve_intensity=True)
    assert pts1.shape == (1, 4)
    np.testing.assert_allclose(pts1[0], [1.0, -2.0, 3.5, 120.0], atol=1e-6)

    # 0x02 CartesianLow (8 B/pt, cm): 1 valid point + 1 no-return (0, 0, 0)
    d2 = struct.pack("<hhhBB", 150, -250, 50, 80, 0) + struct.pack("<hhhBB", 0, 0, 0, 10, 0)
    pts2 = w._parse_livox_packet(_build_livox_sdk2_packet(0x02, 2, d2), preserve_intensity=True)
    assert pts2.shape == (1, 4)
    np.testing.assert_allclose(pts2[0], [1.5, -2.5, 0.5, 80.0], atol=1e-6)

    # 0x03 Spherical (10 B/pt, mm & 0.01 deg): 2 valid + 1 zero-depth no-return
    d3 = (
        struct.pack("<IHHBB", 2000, 9000, 0, 77, 0)       # (2.0, 0.0, 0.0)
        + struct.pack("<IHHBB", 2000, 9000, 9000, 88, 0)  # (0.0, 2.0, 0.0)
        + struct.pack("<IHHBB", 0, 9000, 0, 99, 0)        # dropped
    )
    pts3 = w._parse_livox_packet(_build_livox_sdk2_packet(0x03, 3, d3), preserve_intensity=True)
    assert pts3.shape == (2, 4)
    np.testing.assert_allclose(pts3[0], [2.0, 0.0, 0.0, 77.0], atol=1e-5)
    np.testing.assert_allclose(pts3[1], [0.0, 2.0, 0.0, 88.0], atol=1e-5)

    # 0x00 IMU skipped
    assert w._parse_livox_packet(_build_livox_sdk2_packet(0x00, 1, b"\x00" * 24), True) is None

    # Unknown data_type raises ValueError
    with pytest.raises(ValueError, match="Unsupported Livox PCAP data_type: 0x99"):
        w._parse_livox_packet(_build_livox_sdk2_packet(0x99, 1, b"\x00" * 14), True)


def test_livox_spherical_hand_verified() -> None:
    # Livox-SDK2 LivoxLidarSpherPoint (data_type 0x03):
    # depth = 2000 mm (2.0 m), theta = 60.00 deg (zenith from +Z), phi = 30.00 deg (azimuth from +X)
    # Hand-computed: x = 2*sin(60)*cos(30) = 1.5, y = 2*sin(60)*sin(30) = 0.8660254, z = 2*cos(60) = 1.0
    w = livox_wrapper.LivoxWrapper()
    payload = struct.pack("<IHHBB", 2000, 6000, 3000, 140, 0)
    pts = w._parse_livox_packet(_build_livox_sdk2_packet(0x03, 1, payload), preserve_intensity=True)
    assert pts is not None
    assert pts.shape == (1, 4)
    np.testing.assert_allclose(pts[0], [1.5, 0.8660254, 1.0, 140.0], atol=1e-5)


def test_livox_lvx2_extrinsics_and_no_return(tmp_path: Path) -> None:
    # Public header (24 B) + Private header (5 B) + 1 DeviceInfo (63 B)
    pub_hdr = b"livox_tech".ljust(16, b"\x00") + bytes([2, 0, 0, 0]) + struct.pack("<I", 0xAC0EA767)
    pri_hdr = struct.pack("<IB", 50, 1)
    lidar_id = 0x12345678
    # extrinsic_enable=1, roll=0, pitch=0, yaw=90 deg, x=100 cm (1 m), y=200 cm (2 m), z=50 cm (0.5 m)
    dev_info = struct.pack(
        "<16s16sIBBBffffff",
        b"SN0001".ljust(16, b"\x00"),
        b"BC0001".ljust(16, b"\x00"),
        lidar_id,
        9,
        1,
        1,
        0.0,
        0.0,
        90.0,
        100.0,
        200.0,
        50.0,
    )
    assert len(dev_info) == 63

    # Package: CartesianHigh with (1000, 0, 0) -> local (1,0,0) -> Rz(90)->(0,1,0) + (1,2,0.5) = (1,3,0.5)
    # Plus (0, 0, 0) no-return point which must be dropped BEFORE applying extrinsics.
    pkg_payload = struct.pack("<iiiBB", 1000, 0, 0, 210, 0) + struct.pack("<iiiBB", 0, 0, 0, 99, 0)
    pkg_hdr = bytearray(27)
    pkg_hdr[1:5] = struct.pack("<I", lidar_id)
    pkg_hdr[17] = 0x01
    pkg_hdr[18:22] = struct.pack("<I", len(pkg_payload))
    frame_hdr = struct.pack("<QQQ", 24 + 5 + 63, 0, 0)

    lvx2 = tmp_path / "extrinsic.lvx2"
    lvx2.write_bytes(pub_hdr + pri_hdr + dev_info + frame_hdr + bytes(pkg_hdr) + pkg_payload)

    w = livox_wrapper.LivoxWrapper()
    pts = w._extract_points_from_lvx(str(lvx2), preserve_intensity=True, max_points=None)
    assert pts is not None
    assert pts.shape == (1, 4)
    np.testing.assert_allclose(pts[0], [1.0, 3.0, 0.5, 210.0], atol=1e-5)


def test_livox_lvx1_raises_value_error(tmp_path: Path) -> None:
    lvx1 = tmp_path / "legacy.lvx"
    lvx1.write_bytes(b"livox_tech".ljust(16, b"\x00") + bytes([1, 1, 0, 0]) + b"\x00" * 64)

    w = livox_wrapper.LivoxWrapper()
    with pytest.raises(ValueError, match="LVX1 is not supported in this version"):
        w._extract_points_from_lvx(str(lvx1), preserve_intensity=True, max_points=10)


def test_missing_ouster_sdk_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ouster_wrapper, "OUSTER_SDK_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="pip install ouster-sdk"):
        ouster_wrapper.OusterWrapper(raise_on_missing=True)


def test_missing_velodyne_decoder_raises_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(velodyne_wrapper, "VELODYNE_SDK_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="pip install velodyne-decoder"):
        velodyne_wrapper.VelodyneWrapper(raise_on_missing=True)
