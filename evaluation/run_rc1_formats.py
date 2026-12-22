#!/usr/bin/env python3
"""
Output-format evaluation on tag v0.3.0-rc1.

Workloads (~1M points each) x 5 formats (las, laz, pcd, bin, csv):
- 1 warm-up + 5 measured runs through LiDARConverter.convert() in isolated child processes
  so whole-process-tree peak RSS (parent + recursive children, 50 ms polling) is clean per run.
- Records LAZ compression_method (laspy, laszip, or none/uncompressed fallback).
- Independent round-trip fidelity comparison against direct decoder output.
- Saves raw rows (CSV), summary (JSON), and markdown report under evaluation/results_v0.3.0-rc1/formats_*.
"""

import csv
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import laspy
import numpy as np
import psutil

REPO = Path(__file__).resolve().parent.parent
SAMPLE_DIR = REPO / "Lidar_Converter" / "Sample_Data"
OUT_DIR = REPO / "evaluation" / "results_v0.3.0-rc1"
TMP_DIR = OUT_DIR / "_tmp_formats"

WORKLOADS = [
    ("ouster", SAMPLE_DIR / "ouster/Urban_Drive_.pcap", 5),
    ("velodyne", SAMPLE_DIR / "Velodyne/OfficeWalking_Velodyne-VLS128.pcap", 10),
    ("hesai_pandar128", SAMPLE_DIR / "hesai/hesai_BusyRoad.pcap", 7000),
    ("hesai_xt32m1x", SAMPLE_DIR / "hesai/hesai_YEG3D_Zone1.pcap", 4100),
    ("livox_pcap", SAMPLE_DIR / "Livox/StaticCarIntersection_Livox-HAP.pcap", 10),
    ("livox_lvx2", SAMPLE_DIR / "Livox/Outdoor_sampledata.lvx2", 10),
]
FORMATS = ["las", "laz", "pcd", "bin", "csv"]


def run_child_with_rss(payload: dict) -> tuple[int, dict, float, float]:
    """Run a single conversion via LiDARConverter.convert() in a fresh child process."""
    code = f"""
import json, sys, time
sys.path.insert(0, {str(REPO)!r})
from Lidar_Converter.converter import LiDARConverter
conv = LiDARConverter()
t0 = time.perf_counter()
res = conv.convert({payload['input']!r}, {payload['output']!r}, output_format={payload['fmt']!r}, max_scans={payload['max_scans']})
wall_api = time.perf_counter() - t0
print("JSON_RESULT:" + json.dumps({{
    "success": bool(res.get("success")),
    "points": int(res.get("points_converted", 0)),
    "internal_s": float(res.get("conversion_time", wall_api)),
    "wall_api_s": float(wall_api),
    "warnings": res.get("warnings", []),
    "errors": res.get("errors", []),
    "compression_method": res.get("compression_method"),
}}))
"""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=str(REPO),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peak_bytes = 0
    stop = threading.Event()

    def sampler() -> None:
        nonlocal peak_bytes
        try:
            parent = psutil.Process(proc.pid)
        except psutil.NoSuchProcess:
            return
        while not stop.is_set():
            total = 0
            try:
                for p in [parent] + parent.children(recursive=True):
                    try:
                        total += p.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            if total > peak_bytes:
                peak_bytes = total
            stop.wait(0.05)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    stdout, stderr = proc.communicate()
    stop.set()
    th.join(timeout=1.0)
    wall_proc_s = time.perf_counter() - t0

    parsed = {"success": False, "points": 0, "internal_s": 0.0, "warnings": [], "errors": [stderr[-300:]], "compression_method": None}
    for line in stdout.splitlines():
        if line.startswith("JSON_RESULT:"):
            parsed = json.loads(line[len("JSON_RESULT:"):])
            break
    return proc.returncode, parsed, wall_proc_s, peak_bytes / (1024 ** 2)


def decode_direct(name: str, infile: Path, ms: int) -> np.ndarray:
    """Call the decoder directly (not through any writer) to obtain the reference Nx4 array."""
    sys.path.insert(0, str(REPO))
    if name == "ouster":
        from Lidar_Converter.Wrappers.ouster_wrapper import OusterWrapper
        w = OusterWrapper()
        meta = str(infile.with_suffix(".json"))
        return w._convert_with_python_sdk(str(infile), meta, None, ms, preserve_intensity=True)
    elif name == "velodyne":
        from Lidar_Converter.Wrappers.velodyne_wrapper import VelodyneWrapper
        w = VelodyneWrapper()
        model = w._detect_sensor_model(str(infile)) or "VLP-16"
        return w._convert_with_sdk(str(infile), model, True, ms)
    elif name.startswith("hesai"):
        from Lidar_Converter.Wrappers.hesai_wrapper import HesaiWrapper
        w = HesaiWrapper()
        model = w._detect_sensor_model_from_pcap(str(infile))
        return w._process_pcap(str(infile), model, ms)
    elif name == "livox_pcap":
        from Lidar_Converter.Wrappers.livox_wrapper import LivoxWrapper
        w = LivoxWrapper()
        return w._extract_points_from_pcap(str(infile), True, ms * 100000)
    elif name == "livox_lvx2":
        from Lidar_Converter.Wrappers.livox_wrapper import LivoxWrapper
        w = LivoxWrapper()
        return w._extract_points_from_lvx(str(infile), True, ms * 100000)
    raise ValueError(name)


def read_independent(fmt: str, path: Path) -> tuple[np.ndarray, dict]:
    """Read back converted output via an independent reader."""
    meta = {}
    if fmt in ("las", "laz"):
        las = laspy.read(str(path))
        arr = np.column_stack([
            np.asarray(las.x, dtype=np.float64),
            np.asarray(las.y, dtype=np.float64),
            np.asarray(las.z, dtype=np.float64),
            np.asarray(las.intensity, dtype=np.float64),
        ])
        meta["version"] = f"{las.header.version.major}.{las.header.version.minor}"
        meta["point_format"] = int(las.header.point_format.id)
        meta["scales"] = [float(s) for s in las.header.scales]
        meta["offsets"] = [float(o) for o in las.header.offsets]
        # Check whether LAZ is actually compressed (magic/point_format compression bit)
        if fmt == "laz":
            meta["laz_compressed"] = bool(las.header.are_points_compressed)
        return arr, meta
    elif fmt == "pcd":
        # Skip 11-line ASCII PCD header
        arr = np.loadtxt(str(path), skiprows=11, dtype=np.float64)
        return arr, meta
    elif fmt == "bin":
        arr = np.fromfile(str(path), dtype=np.float32).reshape(-1, 4).astype(np.float64)
        return arr, meta
    elif fmt == "csv":
        arr = np.loadtxt(str(path), delimiter=",", skiprows=1, dtype=np.float64)
        return arr, meta
    raise ValueError(fmt)


def count_raw_slice_bytes(name: str, infile: Path, ms: int) -> tuple[int, str]:
    """Estimate raw input slice bytes consumed."""
    # Proportional to file size vs full-file scan/packet count is not known without scanning whole multi-GB file,
    # so we count actual PCAP/LVX2 bytes read for the requested limit directly.
    import dpkt
    if name in ("hesai_pandar128", "hesai_xt32m1x"):
        total = 24  # PCAP global header
        valid = 0
        with open(infile, "rb") as f:
            pcap = dpkt.pcap.Reader(f)
            for _, buf in pcap:
                total += 16 + len(buf)
                try:
                    eth = dpkt.ethernet.Ethernet(buf)
                    if eth.type == dpkt.ethernet.ETH_TYPE_IP and eth.data.p == dpkt.ip.IP_PROTO_UDP:
                        udp = eth.data.data
                        if udp.dport == 2368 and len(udp.data) >= 100 and udp.data[:2] == b"\xee\xff":
                            valid += 1
                            if valid >= ms:
                                break
                except Exception:
                    pass
        return total, f"exact PCAP bytes (24B hdr + 16B/pkt + frame bytes) to {ms} valid Hesai UDP pkts"
    elif name == "livox_pcap":
        import struct
        total = 24
        pts = 0
        limit = ms * 100000
        with open(infile, "rb") as f:
            pcap = dpkt.pcap.Reader(f)
            for _, buf in pcap:
                total += 16 + len(buf)
                try:
                    eth = dpkt.ethernet.Ethernet(buf)
                    if eth.type == dpkt.ethernet.ETH_TYPE_IP and eth.data.p == dpkt.ip.IP_PROTO_UDP:
                        udp = eth.data.data
                        if udp.dport in (56000, 56001, 56002, 57000, 58000) and len(udp.data) >= 36:
                            dot_num = struct.unpack("<H", udp.data[5:7])[0]
                            dtype = udp.data[10]
                            if dtype in (1, 2, 3):
                                # Approximate upper bound (actual stops on non-zero pts)
                                pts += dot_num
                                if pts >= limit:
                                    break
                except Exception:
                    pass
        return total, f"PCAP bytes (24B hdr + 16B/pkt + frame bytes) to ~{limit:,} Livox dots (incl. no-return)"
    elif name == "livox_lvx2":
        import struct
        # Walk LVX2 frames until ~ms*100k points counted
        total = 0
        pts = 0
        limit = ms * 100000
        with open(infile, "rb") as f:
            pub = f.read(24)
            pri = f.read(5)
            _, dev_cnt = struct.unpack("<IB", pri)
            f.read(63 * dev_cnt)
            f.seek(0, 2)
            fsize = f.tell()
            f.seek(24 + 5 + 63 * dev_cnt)
            while f.tell() < fsize and pts < limit:
                fh = f.read(24)
                if len(fh) < 24:
                    break
                cur, nxt, _ = struct.unpack("<QQQ", fh)
                fend = nxt if nxt > cur else fsize
                while f.tell() < fend and pts < limit:
                    ph = f.read(27)
                    if len(ph) < 27:
                        break
                    dt = ph[17]
                    plen = struct.unpack("<I", ph[18:22])[0]
                    f.seek(plen, 1)
                    if dt == 1:
                        pts += plen // 14
                    elif dt == 2:
                        pts += plen // 8
                    elif dt == 3:
                        pts += plen // 10
                total = f.tell()
                if nxt > cur:
                    f.seek(nxt)
        return total, f"LVX2 bytes from offset 0 to frame reaching ~{limit:,} raw dots"
    elif name == "ouster":
        # Ouster scan bytes = PCAP bytes up to ms full rotations (counted by matching ouster-sdk frame packets ~6480/scan on OS-1-64)
        return infile.stat().st_size, "full PCAP size (exact per-scan raw byte slice not exposed by ouster-sdk iterator)"
    elif name == "velodyne":
        return infile.stat().st_size, "full PCAP size (exact per-scan raw byte slice not exposed by velodyne-decoder iterator)"
    return 0, "unknown"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    summaries = []
    roundtrips = []
    raw_sizes = {}
    laz_uncompressed_flags = []

    for wname, infile, ms in WORKLOADS:
        print(f"\n=== WORKLOAD: {wname} ({infile.name}, max_scans={ms}) ===", flush=True)
        raw_bytes, raw_note = count_raw_slice_bytes(wname, infile, ms)
        raw_sizes[wname] = {"bytes": raw_bytes, "note": raw_note}
        print(f"  Raw slice bytes: {raw_bytes:,} ({raw_note})", flush=True)

        # Reference array directly from decoder
        ref = decode_direct(wname, infile, ms)
        ref_f64 = ref.astype(np.float64)
        print(f"  Direct decoder ref shape: {ref.shape}, dtype={ref.dtype}", flush=True)

        las_bytes_ref = None
        for fmt in FORMATS:
            out_file = TMP_DIR / f"{wname}.{fmt}"
            pts_l, int_t_l, wall_t_l, rss_l, sz_l, comp_methods = [], [], [], [], [], []
            for rep in range(0, 6):
                out_file.unlink(missing_ok=True)
                rc, parsed, wall_proc_s, peak_mib = run_child_with_rss({
                    "input": str(infile), "output": str(out_file), "fmt": fmt, "max_scans": ms,
                })
                sz = out_file.stat().st_size if out_file.exists() else 0
                cm = parsed.get("compression_method") or ""
                if fmt == "laz" and out_file.exists():
                    # Also verify directly from LAS header compression flag
                    try:
                        hdr = laspy.open(str(out_file)).header
                        is_comp = bool(hdr.are_points_compressed)
                        cm = "laspy_or_laszip(compressed)" if is_comp else "NONE(UNCOMPRESSED_FALLBACK)"
                        if not is_comp:
                            laz_uncompressed_flags.append(f"{wname} rep={rep}")
                    except Exception as e:
                        cm = f"ERR({e})"
                raw_rows.append({
                    "workload": wname, "file": infile.name, "max_scans": ms, "format": fmt,
                    "rep": rep, "is_warmup": rep == 0, "success": rc == 0 and parsed.get("success", False),
                    "points": parsed.get("points", 0),
                    "internal_s": round(parsed.get("internal_s", 0.0), 6),
                    "wall_s": round(wall_proc_s, 6),
                    "output_bytes": sz,
                    "peak_rss_mib": round(peak_mib, 2),
                    "compression_method": cm,
                })
                if rep > 0:
                    pts_l.append(parsed.get("points", 0))
                    int_t_l.append(parsed.get("internal_s", 0.0))
                    wall_t_l.append(wall_proc_s)
                    rss_l.append(peak_mib)
                    sz_l.append(sz)
                    comp_methods.append(cm)

            arr_it = np.asarray(int_t_l, dtype=np.float64)
            arr_wt = np.asarray(wall_t_l, dtype=np.float64)
            arr_rs = np.asarray(rss_l, dtype=np.float64)
            med_sz = int(np.median(sz_l))
            pts_med = int(np.median(pts_l))
            if fmt == "las":
                las_bytes_ref = med_sz
            bpm = med_sz / (pts_med / 1_000_000.0) if pts_med > 0 else 0.0
            ratio_vs_las = (med_sz / las_bytes_ref) if (las_bytes_ref and las_bytes_ref > 0) else 0.0
            ratio_vs_raw = (med_sz / raw_bytes) if raw_bytes > 0 else 0.0

            q25, q50, q75 = np.percentile(arr_it, [25, 50, 75])
            summaries.append({
                "workload": wname, "format": fmt, "n": len(arr_it), "points": pts_med,
                "int_s_median": round(float(q50), 4), "int_s_iqr": round(float(q75 - q25), 4),
                "int_s_mean": round(float(arr_it.mean()), 4), "int_s_std": round(float(arr_it.std(ddof=1)), 4),
                "int_s_min": round(float(arr_it.min()), 4), "int_s_max": round(float(arr_it.max()), 4),
                "wall_s_median": round(float(np.median(arr_wt)), 4),
                "wall_s_mean": round(float(arr_wt.mean()), 4),
                "wall_s_std": round(float(arr_wt.std(ddof=1)), 4),
                "rss_median_mib": round(float(np.median(arr_rs)), 1),
                "rss_max_mib": round(float(arr_rs.max()), 1),
                "output_bytes": med_sz,
                "bytes_per_mpts": round(bpm, 0),
                "ratio_vs_las": round(ratio_vs_las, 4),
                "ratio_vs_raw": round(ratio_vs_raw, 4),
                "compression_method": comp_methods[-1] if comp_methods else "",
            })

            # Independent round-trip check on final written file
            got, rmeta = read_independent(fmt, out_file)
            cnt_eq = (len(got) == len(ref_f64))
            if cnt_eq:
                dxyz_mm = np.abs(got[:, :3] - ref_f64[:, :3]) * 1000.0
                dint = np.abs(got[:, 3] - ref_f64[:, 3])
                int_diff_cnt = int(np.sum(got[:, 3] != ref_f64[:, 3]))
                rt = {
                    "workload": wname, "format": fmt, "count_equal": True,
                    "ref_points": len(ref_f64), "got_points": len(got),
                    "max_err_x_mm": round(float(dxyz_mm[:, 0].max()), 4),
                    "max_err_y_mm": round(float(dxyz_mm[:, 1].max()), 4),
                    "max_err_z_mm": round(float(dxyz_mm[:, 2].max()), 4),
                    "mean_err_x_mm": round(float(dxyz_mm[:, 0].mean()), 6),
                    "mean_err_y_mm": round(float(dxyz_mm[:, 1].mean()), 6),
                    "mean_err_z_mm": round(float(dxyz_mm[:, 2].mean()), 6),
                    "max_err_int": round(float(dint.max()), 6),
                    "mean_err_int": round(float(dint.mean()), 6),
                    "int_diff_count": int_diff_cnt,
                    "meta": rmeta,
                }
            else:
                rt = {
                    "workload": wname, "format": fmt, "count_equal": False,
                    "ref_points": len(ref_f64), "got_points": len(got), "meta": rmeta,
                }
            roundtrips.append(rt)
            print(
                f"  [{fmt:3s}] int={q50:.3f}s wall={np.median(arr_wt):.3f}s sz={med_sz/1024/1024:.2f}MiB "
                f"(xLAS={ratio_vs_las:.3f}) rss={np.median(arr_rs):.1f}/{arr_rs.max():.1f}MiB "
                f"rt_eq={cnt_eq} max_mm=({rt.get('max_err_x_mm')},{rt.get('max_err_y_mm')},{rt.get('max_err_z_mm')}) "
                f"int_diff={rt.get('int_diff_count')} cm={comp_methods[-1]}",
                flush=True,
            )
            out_file.unlink(missing_ok=True)

    # Save raw CSV
    csv_path = OUT_DIR / "formats_timings.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        w.writeheader()
        w.writerows(raw_rows)

    # Save JSON summary
    json_path = OUT_DIR / "formats_summary.json"
    json_path.write_text(
        json.dumps({
            "raw_slice_sizes": raw_sizes,
            "laz_uncompressed_fallbacks": laz_uncompressed_flags,
            "summaries": summaries,
            "roundtrips": roundtrips,
        }, indent=2),
        encoding="utf-8",
    )

    # Write markdown report
    md = [
        "# Output-Format Evaluation Report (`v0.3.0-rc1`)",
        "",
        f"- **LAZ uncompressed fallbacks detected:** {len(laz_uncompressed_flags)}"
        + (f" ({laz_uncompressed_flags})" if laz_uncompressed_flags else " (none — all LAZ files compressed)"),
        "- **Whole-process-tree peak RSS:** `psutil` parent + recursive children, 50 ms sampling.",
        "- **LAS header convention:** version `1.2`, point format `1`, scale `0.001 m` (1 mm), offset = coordinate mean, intensity cast directly to `uint16`.",
        "",
        "## 1. Timing, Size & Memory Summary (`n = 5`, 1 Warm-Up Discarded)",
        "",
        "| Workload | Format | Points | Int Median (s) | Int IQR (s) | Int Mean ± Std (s) | Int Min – Max (s) | Wall Median (s) | Size (MB/Mpts) | Ratio vs LAS | Ratio vs Raw | Peak RSS Med / Max (MiB) | LAZ Method |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        md.append(
            f"| `{s['workload']}` | `{s['format']}` | {s['points']:,} | "
            f"{s['int_s_median']:.3f} | {s['int_s_iqr']:.3f} | "
            f"{s['int_s_mean']:.3f} ± {s['int_s_std']:.3f} | "
            f"{s['int_s_min']:.3f} – {s['int_s_max']:.3f} | "
            f"{s['wall_s_median']:.3f} | {s['bytes_per_mpts']/1024/1024:.2f} | "
            f"{s['ratio_vs_las']:.3f} | {s['ratio_vs_raw']:.3f} | "
            f"{s['rss_median_mib']:.1f} / {s['rss_max_mib']:.1f} | {s['compression_method']} |"
        )
    md += [
        "",
        "## 2. Independent Round-Trip Fidelity (vs Direct Decoder Array)",
        "",
        "| Workload | Format | Count Equal | Max Err X/Y/Z (mm) | Mean Err X/Y/Z (mm) | Max / Mean Int Err | Int Diff Count |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for rt in roundtrips:
        if rt["count_equal"]:
            md.append(
                f"| `{rt['workload']}` | `{rt['format']}` | YES | "
                f"{rt['max_err_x_mm']:.4f} / {rt['max_err_y_mm']:.4f} / {rt['max_err_z_mm']:.4f} | "
                f"{rt['mean_err_x_mm']:.5f} / {rt['mean_err_y_mm']:.5f} / {rt['mean_err_z_mm']:.5f} | "
                f"{rt['max_err_int']:.4f} / {rt['mean_err_int']:.6f} | {rt['int_diff_count']:,} |"
            )
        else:
            md.append(f"| `{rt['workload']}` | `{rt['format']}` | **NO** ({rt['ref_points']} vs {rt['got_points']}) | - | - | - | - |")

    (OUT_DIR / "formats_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print("FORMATS EVAL DONE.")


if __name__ == "__main__":
    main()
