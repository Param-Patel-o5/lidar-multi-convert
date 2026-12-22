"""Regression tests. Inputs are synthetic and built from vendor specifications; they guard against changes and are not independent validation of the decoders."""

import struct
from pathlib import Path

import dpkt

from Lidar_Converter.detector import VendorDetector


def _write_udp_pcap(path: Path, dport: int, payload: bytes, count: int = 12) -> None:
    """Write a minimal Ethernet/IPv4/UDP PCAP containing synthetic payloads."""
    with open(path, "wb") as f:
        writer = dpkt.pcap.Writer(f)
        for i in range(count):
            udp = dpkt.udp.UDP(sport=50000, dport=dport, data=payload)
            udp.ulen = len(udp)
            ip = dpkt.ip.IP(
                src=b"\xc0\xa8\x01\x64",
                dst=b"\xc0\xa8\x01\x01",
                p=dpkt.ip.IP_PROTO_UDP,
                data=udp,
            )
            ip.len = len(ip)
            eth = dpkt.ethernet.Ethernet(
                src=b"\x00\x11\x22\x33\x44\x55",
                dst=b"\xff\xff\xff\xff\xff\xff",
                type=dpkt.ethernet.ETH_TYPE_IP,
                data=ip,
            )
            writer.writepkt(bytes(eth), ts=1700000000.0 + i * 0.001)


def test_detect_velodyne_pcap(tmp_path: Path) -> None:
    payload = b"\xff\xee" + b"\x00" * 1204  # 1206-byte Velodyne packet
    p = tmp_path / "capture_velodyne.pcap"
    _write_udp_pcap(p, dport=2368, payload=payload)

    res = VendorDetector().detect_vendor(str(p))
    assert res["success"] is True
    assert res["vendor_name"] == "velodyne"
    assert abs(res["confidence"] - min(res["metadata"]["best_score"] / 14.5, 1.0)) < 1e-9


def test_detect_hesai_pcap(tmp_path: Path) -> None:
    payload = b"\xee\xff\x06\x01\x00\x00\x20\x08\x00\x04" + b"\x00" * 1070
    p = tmp_path / "capture_hesai.pcap"
    _write_udp_pcap(p, dport=2368, payload=payload)

    res = VendorDetector().detect_vendor(str(p))
    assert res["success"] is True
    assert res["vendor_name"] == "hesai"


def test_detect_ouster_pcap_with_companion_json(tmp_path: Path) -> None:
    payload = b"\x01\x00" + b"\x00" * 100
    p = tmp_path / "ouster_scan.pcap"
    _write_udp_pcap(p, dport=7502, payload=payload)
    (tmp_path / "ouster_scan.json").write_text(
        '{"sensor_info": {"prod_line": "OS-1"}, "lidar_mode": "1024x10", "beam_altitude_angles": [0.0]}',
        encoding="utf-8",
    )

    res = VendorDetector().detect_vendor(str(p))
    assert res["success"] is True
    assert res["vendor_name"] == "ouster"


def test_detect_livox_pcap(tmp_path: Path) -> None:
    # Livox-SDK2 Ethernet packet header (36 bytes) on port 57000
    payload = struct.pack("<BHHHHBBB", 0, 50, 0, 1, 0, 0, 0x01, 0) + b"\x00" * 38
    p = tmp_path / "livox_capture.pcap"
    _write_udp_pcap(p, dport=57000, payload=payload)

    res = VendorDetector().detect_vendor(str(p))
    assert res["success"] is True
    assert res["vendor_name"] == "livox"


def test_detect_livox_lvx2_and_lvx1(tmp_path: Path) -> None:
    lvx2 = tmp_path / "sample.lvx2"
    lvx2.write_bytes(b"livox_tech".ljust(16, b"\x00") + bytes([2, 0, 0, 0]) + b"\x00" * 64)
    res2 = VendorDetector().detect_vendor(str(lvx2))
    assert res2["success"] is True
    assert res2["vendor_name"] == "livox"

    # LVX1 files are still detected as Livox (conversion raises ValueError)
    lvx1 = tmp_path / "sample.lvx"
    lvx1.write_bytes(b"livox_tech".ljust(16, b"\x00") + bytes([1, 1, 0, 0]) + b"\x00" * 64)
    res1 = VendorDetector().detect_vendor(str(lvx1))
    assert res1["success"] is True
    assert res1["vendor_name"] == "livox"


def test_detect_corrupt_file_fails(tmp_path: Path) -> None:
    corrupt = tmp_path / "random.bin"
    corrupt.write_bytes(b"\xde\xad\xbe\xef" * 64)

    res = VendorDetector().detect_vendor(str(corrupt))
    assert res["success"] is False
    assert res["vendor_name"] is None
