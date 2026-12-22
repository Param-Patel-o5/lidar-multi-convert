"""Regression tests. Inputs are synthetic and built from vendor specifications; they guard against changes and are not independent validation of the decoders."""

import json
import subprocess
import sys
from pathlib import Path

from Lidar_Converter.converter import LiDARConverter


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "Lidar_Converter.cli", *args],
        capture_output=True,
        text=True,
    )


def test_cli_health_json() -> None:
    r = _run_cli("--log-level", "ERROR", "--output-format", "json", "health")
    assert r.returncode == 0
    payload = json.loads(r.stdout)
    assert "vendors" in payload
    for vendor in ("ouster", "velodyne", "hesai", "livox"):
        assert vendor in payload["vendors"]


def test_cli_removed_test_subcommand_rejected() -> None:
    r = _run_cli("test", "dummy.pcap")
    assert r.returncode == 2
    assert "invalid choice: 'test'" in r.stderr


def test_cli_missing_input_file_fails(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pcap"
    r = _run_cli("convert", str(missing), "-o", str(tmp_path / "out.las"))
    assert r.returncode != 0


def test_converter_unsupported_output_format(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy.pcap"
    dummy.write_bytes(b"\x00" * 64)
    conv = LiDARConverter()
    res = conv.convert(str(dummy), str(tmp_path / "out.ply"), output_format="ply")
    assert res["success"] is False
