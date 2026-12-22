"""Regression tests. Inputs are synthetic and built from vendor specifications; they guard against changes and are not independent validation of the decoders."""

from pathlib import Path

import laspy
import numpy as np
import pytest

from Lidar_Converter.Wrappers.base_wrapper import BaseVendorWrapper


class _DummyWrapper(BaseVendorWrapper):
    def get_vendor_name(self) -> str:
        return "dummy"

    def validate_sdk_installation(self):
        return {"available": True, "version": "0", "method": "dummy"}

    def convert_to_las(self, input_path, output_path, **kwargs):
        return {"success": False}

    def convert(self, input_path, output_format, output_path, **kwargs):
        return {"success": False}

    def get_vendor_info(self):
        return {}

    def validate_conversion(self, input_path, output_path):
        return True


SAMPLE_POINTS = np.array(
    [
        [1.234567, -2.345678, 0.500000, 120.0],
        [10.500000, 20.250000, -1.750000, 255.0],
        [-3.125000, 0.000000, 4.875000, 0.0],
        [0.001000, 100.000000, 12.345000, 42.0],
    ],
    dtype=np.float32,
)


def test_las_roundtrip_1mm_tolerance(tmp_path: Path) -> None:
    w = _DummyWrapper()
    out = tmp_path / "out.las"
    w._create_las_file(SAMPLE_POINTS, str(out), preserve_intensity=True)

    las = laspy.read(str(out))
    assert len(las.points) == len(SAMPLE_POINTS)
    assert (las.header.version.major, las.header.version.minor) == (1, 2)
    assert las.header.point_format.id == 1
    np.testing.assert_allclose(las.header.scales, [0.001, 0.001, 0.001])

    xyz = np.column_stack([las.x, las.y, las.z])
    np.testing.assert_allclose(xyz, SAMPLE_POINTS[:, :3], atol=0.001)  # 1 mm scale
    np.testing.assert_array_equal(np.asarray(las.intensity), SAMPLE_POINTS[:, 3].astype(np.uint16))


def test_laz_roundtrip_1mm_tolerance(tmp_path: Path) -> None:
    w = _DummyWrapper()
    las_path = tmp_path / "src.las"
    laz_path = tmp_path / "out.laz"
    w._create_las_file(SAMPLE_POINTS, str(las_path), preserve_intensity=True)
    res = w._compress_las_to_laz(str(las_path), str(laz_path))
    assert res["success"] is True

    laz = laspy.read(str(laz_path))
    assert laz.header.are_points_compressed is True
    assert len(laz.points) == len(SAMPLE_POINTS)
    xyz = np.column_stack([laz.x, laz.y, laz.z])
    np.testing.assert_allclose(xyz, SAMPLE_POINTS[:, :3], atol=0.001)  # 1 mm scale
    np.testing.assert_array_equal(np.asarray(laz.intensity), SAMPLE_POINTS[:, 3].astype(np.uint16))


def test_pcd_roundtrip_ascii_tolerance(tmp_path: Path) -> None:
    w = _DummyWrapper()
    out = tmp_path / "out.pcd"
    res = w._points_to_pcd(SAMPLE_POINTS, str(out), preserve_intensity=True)
    assert res["success"] is True

    # Independent reader: numpy text parsing after 11-line ASCII PCD header
    data = np.loadtxt(str(out), skiprows=11)
    assert data.shape == SAMPLE_POINTS.shape
    np.testing.assert_allclose(data[:, :3], SAMPLE_POINTS[:, :3], atol=1e-5)  # %.6f format
    np.testing.assert_allclose(data[:, 3], SAMPLE_POINTS[:, 3], atol=0.1)  # %.1f intensity


def test_bin_roundtrip_float32_tolerance(tmp_path: Path) -> None:
    w = _DummyWrapper()
    out = tmp_path / "out.bin"
    res = w._points_to_bin(SAMPLE_POINTS, str(out))
    assert res["success"] is True

    data = np.fromfile(str(out), dtype=np.float32).reshape(-1, 4)
    assert data.shape == SAMPLE_POINTS.shape
    np.testing.assert_allclose(data, SAMPLE_POINTS, atol=1e-6)


def test_csv_roundtrip_with_and_without_intensity(tmp_path: Path) -> None:
    w = _DummyWrapper()
    out_int = tmp_path / "with_int.csv"
    res = w._points_to_csv(SAMPLE_POINTS, str(out_int), preserve_intensity=True)
    assert res["success"] is True
    data = np.loadtxt(str(out_int), delimiter=",", skiprows=1)
    assert data.shape == SAMPLE_POINTS.shape
    np.testing.assert_allclose(data[:, :3], SAMPLE_POINTS[:, :3], atol=1e-5)  # %.6f format
    np.testing.assert_allclose(data[:, 3], SAMPLE_POINTS[:, 3], atol=1e-5)

    out_no_int = tmp_path / "no_int.csv"
    res2 = w._points_to_csv(SAMPLE_POINTS, str(out_no_int), preserve_intensity=False)
    assert res2["success"] is True
    data2 = np.loadtxt(str(out_no_int), delimiter=",", skiprows=1)
    assert data2.shape == (len(SAMPLE_POINTS), 3)
    np.testing.assert_allclose(data2, SAMPLE_POINTS[:, :3], atol=1e-5)


@pytest.mark.parametrize("preserve", [False])
def test_las_no_intensity_zeros(tmp_path: Path, preserve: bool) -> None:
    w = _DummyWrapper()
    out = tmp_path / "no_int.las"
    w._create_las_file(SAMPLE_POINTS, str(out), preserve_intensity=preserve)
    las = laspy.read(str(out))
    assert np.all(np.asarray(las.intensity) == 0)
