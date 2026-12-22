"""Regression tests. Inputs are synthetic and built from vendor specifications; they guard against changes and are not independent validation of the decoders."""

from pathlib import Path

import pytest

from Lidar_Converter.converter import LiDARConverter
from Lidar_Converter.detector import VendorDetector

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "Lidar_Converter" / "Sample_Data"


@pytest.mark.skipif(not SAMPLE_DIR.exists(), reason="Sample_Data directory not present")
def test_sample_data_detection_all_13() -> None:
    files = sorted(
        p for p in SAMPLE_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pcap", ".lvx2"}
    )
    assert len(files) == 13
    det = VendorDetector()
    for p in files:
        res = det.detect_vendor(str(p))
        assert res["success"] is True, p.name
        assert res["vendor_name"] == p.parent.name.lower(), p.name


@pytest.mark.skipif(not SAMPLE_DIR.exists(), reason="Sample_Data directory not present")
def test_sample_data_smoke_convert_one_per_vendor(tmp_path: Path) -> None:
    conv = LiDARConverter()
    cases = [
        ("Velodyne/CarLoop_Velodyne-VLP16.pcap", 1),
        ("ouster/Urban_Drive_.pcap", 1),
        ("hesai/hesai_BusyRoad.pcap", 50),
        ("Livox/StaticCarIntersection_Livox-HAP.pcap", 1),
    ]
    for rel, ms in cases:
        out = tmp_path / f"{Path(rel).stem}.las"
        res = conv.convert(str(SAMPLE_DIR / rel), str(out), output_format="las", max_scans=ms)
        assert res["success"] is True, rel
        assert res["points_converted"] > 0
        assert out.exists() and out.stat().st_size > 0
