#!/usr/bin/env python3
"""
Final evaluation runner for lidar-converter (recreated standalone script).

NOTE: Recreated from the temporary stdin scripts used during the v-paper-freeze
evaluation; parameterized with CLI arguments and zero hardcoded personal paths.
"""

import argparse
import csv
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import laspy
import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from Lidar_Converter.converter import LiDARConverter
from Lidar_Converter.detector import VendorDetector


def collect_specs() -> dict:
    pkgs = ["ouster-sdk", "velodyne-decoder", "dpkt", "laspy", "numpy", "scipy", "pandas", "rich", "tqdm"]
    versions = {}
    for pk in pkgs:
        try:
            versions[pk] = importlib.metadata.version(pk)
        except Exception:
            versions[pk] = "not installed"
    return {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "python_version": platform.python_version(),
        "library_versions": versions,
    }


def run_detection_and_slices(sample_dir: Path, slice_dir: Path) -> tuple[list[dict], list[dict]]:
    files = sorted(
        p for p in sample_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pcap", ".lvx2"}
    )
    det = VendorDetector()
    conv = LiDARConverter()
    slice_dir.mkdir(parents=True, exist_ok=True)

    det_rows, slice_rows = [], []
    for p in files:
        res = det.detect_vendor(str(p))
        vs = res.get("metadata", {}).get("vendor_scores", {})
        sv = sorted(vs.items(), key=lambda x: x[1], reverse=True)
        ru = f"{sv[1][0]} ({sv[1][1]:.2f})" if len(sv) > 1 else "None (0.00)"
        det_rows.append({
            "file": p.name,
            "true_vendor": p.parent.name.lower(),
            "detected_vendor": res.get("vendor_name"),
            "score": round(res.get("metadata", {}).get("best_score", 0.0), 3),
            "confidence_pct": round(res.get("confidence", 0.0) * 100, 2),
            "runner_up": ru,
        })

        v_dir = p.parent.name.lower()
        ms = 600 if v_dir == "hesai" else 5
        counts_what = {
            "ouster": "360° scans",
            "velodyne": "360° scans",
            "hesai": "UDP packets",
            "livox": "100k-point units (max_points = max_scans * 100,000)",
        }[v_dir]
        out_las = slice_dir / f"{p.stem}_eval.las"
        cres = conv.convert(str(p), str(out_las), output_format="las", max_scans=ms)
        row = {
            "file": p.name,
            "vendor": cres.get("vendor"),
            "max_scans": ms,
            "max_scans_counts": counts_what,
            "success": cres.get("success"),
            "points": cres.get("points_converted"),
            "error": cres.get("errors"),
        }
        if cres.get("success") and out_las.exists():
            las = laspy.read(str(out_las))
            x = np.asarray(las.x, dtype=np.float64)
            y = np.asarray(las.y, dtype=np.float64)
            z = np.asarray(las.z, dtype=np.float64)
            r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
            row.update({
                "nan_inf": int(
                    np.isnan(x).sum() + np.isnan(y).sum() + np.isnan(z).sum()
                    + np.isinf(x).sum() + np.isinf(y).sum() + np.isinf(z).sum()
                ),
                "bbox_min": [round(float(x.min()), 3), round(float(y.min()), 3), round(float(z.min()), 3)],
                "bbox_max": [round(float(x.max()), 3), round(float(y.max()), 3), round(float(z.max()), 3)],
                "range_min": round(float(r.min()), 4),
                "range_max": round(float(r.max()), 4),
            })
        slice_rows.append(row)
    return det_rows, slice_rows


def run_benchmarks(sample_dir: Path, bench_dir: Path, csv_path: Path, reps: int) -> list[dict]:
    bench_dir.mkdir(parents=True, exist_ok=True)
    benchmarks = [
        ("ouster", sample_dir / "ouster/Urban_Drive_.pcap", [1, 3, 5]),
        ("velodyne", sample_dir / "Velodyne/OfficeWalking_Velodyne-VLS128.pcap", [2, 5, 10]),
        ("hesai_pandar128", sample_dir / "hesai/hesai_BusyRoad.pcap", [1500, 3500, 7000]),
        ("hesai_xt32m1x", sample_dir / "hesai/hesai_YEG3D_Zone1.pcap", [900, 2000, 4100]),
        ("livox_pcap", sample_dir / "Livox/StaticCarIntersection_Livox-HAP.pcap", [2, 5, 10]),
        ("livox_lvx2", sample_dir / "Livox/Outdoor_sampledata.lvx2", [2, 5, 10]),
    ]
    raw_rows, summary = [], []
    for path_name, infile, levels in benchmarks:
        for ms in levels:
            out_las = str(bench_dir / f"{path_name}_{ms}.las")
            cmd = [
                sys.executable, "-m", "Lidar_Converter.cli",
                "--output-format", "json",
                "convert", str(infile), "-o", out_las, "--max-scans", str(ms),
            ]
            pts_list, int_t_list, wall_t_list, int_tput, wall_tput = [], [], [], [], []
            for rep in range(0, reps + 1):
                t0 = time.perf_counter()
                proc = subprocess.run(cmd, capture_output=True, text=True)
                wall_t = time.perf_counter() - t0
                if proc.returncode != 0:
                    continue
                data = json.loads(proc.stdout[proc.stdout.rfind("{"):])
                pts = data.get("points_converted", 0)
                int_t = data.get("conversion_time", wall_t)
                raw_rows.append({
                    "path": path_name,
                    "file": infile.name,
                    "max_scans": ms,
                    "rep": rep,
                    "is_warmup": rep == 0,
                    "points": pts,
                    "internal_time_s": round(int_t, 6),
                    "wall_time_s": round(wall_t, 6),
                    "internal_pts_per_s": round(pts / int_t, 2) if int_t > 0 else 0.0,
                    "wall_pts_per_s": round(pts / wall_t, 2) if wall_t > 0 else 0.0,
                })
                if rep > 0:
                    pts_list.append(pts)
                    int_t_list.append(int_t)
                    wall_t_list.append(wall_t)
                    int_tput.append(pts / int_t if int_t > 0 else 0.0)
                    wall_tput.append(pts / wall_t if wall_t > 0 else 0.0)
            summary.append({
                "path": path_name,
                "file": infile.name,
                "max_scans": ms,
                "points": int(np.mean(pts_list)) if pts_list else 0,
                "internal_time_mean_s": round(float(np.mean(int_t_list)), 3) if int_t_list else 0.0,
                "tput_internal_mean": round(float(np.mean(int_tput)), 1) if int_tput else 0.0,
                "tput_internal_std": round(float(np.std(int_tput, ddof=1)), 1) if len(int_tput) > 1 else 0.0,
                "wall_time_mean_s": round(float(np.mean(wall_t_list)), 3) if wall_t_list else 0.0,
                "tput_wall_mean": round(float(np.mean(wall_tput)), 1) if wall_tput else 0.0,
                "tput_wall_std": round(float(np.std(wall_tput, ddof=1)), 1) if len(wall_tput) > 1 else 0.0,
            })

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run final detection, slice, and throughput evaluation.")
    parser.add_argument("--sample-dir", type=Path, default=Path("Lidar_Converter/Sample_Data"))
    parser.add_argument("--output-dir", type=Path, default=Path("Lidar_Converter/Output"))
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    specs = collect_specs()
    det_rows, slice_rows = run_detection_and_slices(args.sample_dir, args.output_dir / "final_eval_slices")
    (args.output_dir / "final_eval_part1_3.json").write_text(
        json.dumps({"specs": specs, "detection": det_rows, "slices": slice_rows}, indent=2),
        encoding="utf-8",
    )
    if not args.skip_bench:
        summary = run_benchmarks(
            args.sample_dir,
            args.output_dir / "final_eval_bench",
            args.output_dir / "final_eval_timings.csv",
            args.reps,
        )
        (args.output_dir / "final_eval_bench_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
