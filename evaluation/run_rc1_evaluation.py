#!/usr/bin/env python3
"""
Final evaluation runner for tag v0.3.0-rc1.

Adds 50 ms psutil RSS peak sampling, CV% reporting, automatic 8-repeat rerun
for any level with internal CV > 15%, and comparison against cleanup_baseline_v2.
Writes exclusively to evaluation/results_v0.3.0-rc1/.
"""

import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import laspy
import numpy as np
import psutil

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
import Lidar_Converter  # noqa: E402
from Lidar_Converter.converter import LiDARConverter  # noqa: E402
from Lidar_Converter.detector import VendorDetector  # noqa: E402

SAMPLE_DIR = REPO / "Lidar_Converter" / "Sample_Data"
BASELINE_V2 = REPO / "Lidar_Converter" / "Output" / "cleanup_baseline_v2"
OUT_DIR = REPO / "evaluation" / "results_v0.3.0-rc1"
SLICE_DIR = OUT_DIR / "_tmp_slices"
BENCH_DIR = OUT_DIR / "_tmp_bench"


def collect_specs() -> dict:
    pkgs = ["ouster-sdk", "velodyne-decoder", "dpkt", "laspy", "numpy", "scipy", "pandas", "rich", "tqdm", "psutil"]
    versions = {}
    for pk in pkgs:
        try:
            versions[pk] = importlib.metadata.version(pk)
        except Exception:
            versions[pk] = "not installed"
    return {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True).strip(),
        "package_file": str(Path(Lidar_Converter.__file__).resolve()),
        "package_version": Lidar_Converter.__version__,
        "os": platform.platform(),
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gib": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "python_version": platform.python_version(),
        "library_versions": versions,
    }


def hash_las(path: Path) -> dict:
    las = laspy.read(str(path))
    h = hashlib.sha256()
    for name in ("x", "y", "z", "intensity"):
        arr = np.asarray(getattr(las, name))
        h.update(name.encode("ascii"))
        h.update(str(arr.dtype).encode("ascii"))
        h.update(arr.tobytes())
    return {
        "sha256": h.hexdigest(),
        "points": len(las.points),
        "version": f"{las.header.version.major}.{las.header.version.minor}",
        "point_format": int(las.header.point_format.id),
        "scales": [float(s) for s in las.header.scales],
        "offsets": [float(o) for o in las.header.offsets],
    }


def run_detection_and_baseline_check() -> tuple[list[dict], list[str]]:
    SLICE_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p for p in SAMPLE_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pcap", ".lvx2"}
    )
    det = VendorDetector()
    conv = LiDARConverter()
    base = json.loads((BASELINE_V2 / "hashes.json").read_text(encoding="utf-8"))

    det_rows = []
    mismatches = []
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

        ms = 600 if p.parent.name.lower() == "hesai" else 5
        out_las = SLICE_DIR / f"{p.stem}_eval.las"
        cres = conv.convert(str(p), str(out_las), output_format="las", max_scans=ms)
        if not cres.get("success") or not out_las.exists():
            mismatches.append(f"CONVERSION FAILED: {p.name}: {cres}")
            continue
        got = {"max_scans": ms, **hash_las(out_las)}
        if got != base.get(p.name):
            mismatches.append(f"HASH/HEADER MISMATCH: {p.name}\n  base={base.get(p.name)}\n  got ={got}")
    return det_rows, mismatches


def run_ablation_and_check() -> tuple[bool, str]:
    cmd = [
        sys.executable,
        str(REPO / "evaluation" / "run_detection_ablation.py"),
        "--sample-dir", str(SAMPLE_DIR),
        "--output-dir", str(OUT_DIR),
    ]
    r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True)
    if r.returncode != 0:
        return False, f"Ablation failed (rc={r.returncode}): {r.stderr}"
    base_csv = (BASELINE_V2 / "detection_ablation.csv").read_bytes()
    curr_csv = (OUT_DIR / "detection_ablation.csv").read_bytes()
    if base_csv != curr_csv:
        return False, "detection_ablation.csv differs from cleanup_baseline_v2!"
    return True, "byte-identical to cleanup_baseline_v2/detection_ablation.csv"


def run_with_rss(cmd: list[str]) -> tuple[int, str, str, float, float]:
    """Run subprocess while sampling RSS every 50 ms. Returns rc, stdout, stderr, wall_s, peak_rss_mib."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak_bytes = 0
    stop_evt = threading.Event()

    def sampler() -> None:
        nonlocal peak_bytes
        try:
            ps = psutil.Process(proc.pid)
        except psutil.NoSuchProcess:
            return
        while not stop_evt.is_set():
            try:
                rss = ps.memory_info().rss
                if rss > peak_bytes:
                    peak_bytes = rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            stop_evt.wait(0.05)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    stdout, stderr = proc.communicate()
    stop_evt.set()
    th.join(timeout=1.0)
    wall_s = time.perf_counter() - t0
    return proc.returncode, stdout, stderr, wall_s, peak_bytes / (1024 ** 2)


def run_level(path_name: str, infile: Path, ms: int, reps: int, phase: str) -> tuple[list[dict], dict]:
    out_las = str(BENCH_DIR / f"{path_name}_{ms}.las")
    cmd = [
        sys.executable, "-m", "Lidar_Converter.cli",
        "--output-format", "json",
        "convert", str(infile), "-o", out_las, "--max-scans", str(ms),
    ]
    rows = []
    pts_l, int_t_l, wall_t_l, int_tput, wall_tput, rss_l = [], [], [], [], [], []
    for rep in range(0, reps + 1):
        rc, stdout, stderr, wall_t, peak_mib = run_with_rss(cmd)
        if rc != 0:
            rows.append({
                "phase": phase, "path": path_name, "file": infile.name, "max_scans": ms,
                "rep": rep, "is_warmup": rep == 0, "status": f"ERR({rc})",
                "points": 0, "internal_time_s": 0.0, "wall_time_s": round(wall_t, 6),
                "internal_pts_per_s": 0.0, "wall_pts_per_s": 0.0, "peak_rss_mib": round(peak_mib, 2),
            })
            continue
        data = json.loads(stdout[stdout.rfind("{"):])
        pts = data.get("points_converted", 0)
        int_t = data.get("conversion_time", wall_t)
        rows.append({
            "phase": phase, "path": path_name, "file": infile.name, "max_scans": ms,
            "rep": rep, "is_warmup": rep == 0, "status": "OK",
            "points": pts,
            "internal_time_s": round(int_t, 6),
            "wall_time_s": round(wall_t, 6),
            "internal_pts_per_s": round(pts / int_t, 2) if int_t > 0 else 0.0,
            "wall_pts_per_s": round(pts / wall_t, 2) if wall_t > 0 else 0.0,
            "peak_rss_mib": round(peak_mib, 2),
        })
        if rep > 0:
            pts_l.append(pts)
            int_t_l.append(int_t)
            wall_t_l.append(wall_t)
            int_tput.append(pts / int_t if int_t > 0 else 0.0)
            wall_tput.append(pts / wall_t if wall_t > 0 else 0.0)
            rss_l.append(peak_mib)

    im = float(np.mean(int_tput)) if int_tput else 0.0
    isd = float(np.std(int_tput, ddof=1)) if len(int_tput) > 1 else 0.0
    wm = float(np.mean(wall_tput)) if wall_tput else 0.0
    wsd = float(np.std(wall_tput, ddof=1)) if len(wall_tput) > 1 else 0.0
    cv_pct = (isd / im * 100.0) if im > 0 else 0.0
    summary = {
        "phase": phase,
        "path": path_name,
        "file": infile.name,
        "max_scans": ms,
        "reps": len(int_tput),
        "points": int(np.mean(pts_l)) if pts_l else 0,
        "internal_mean_pts_s": round(im, 1),
        "internal_std_pts_s": round(isd, 1),
        "internal_cv_pct": round(cv_pct, 2),
        "wall_mean_pts_s": round(wm, 1),
        "wall_std_pts_s": round(wsd, 1),
        "peak_rss_mean_mib": round(float(np.mean(rss_l)), 2) if rss_l else 0.0,
        "peak_rss_max_mib": round(float(np.max(rss_l)), 2) if rss_l else 0.0,
    }
    return rows, summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    specs = collect_specs()
    print(f"Running v0.3.0-rc1 eval at {specs['commit'][:7]} ({specs['package_file']})")

    det_rows, baseline_mismatches = run_detection_and_baseline_check()
    abl_ok, abl_msg = run_ablation_and_check()
    print(f"Detection: {sum(1 for r in det_rows if r['detected_vendor'] == r['true_vendor'])}/{len(det_rows)}, "
          f"baseline mismatches: {len(baseline_mismatches)}, ablation: {abl_msg}")

    benchmarks = [
        ("ouster", SAMPLE_DIR / "ouster/Urban_Drive_.pcap", [1, 3, 5]),
        ("velodyne", SAMPLE_DIR / "Velodyne/OfficeWalking_Velodyne-VLS128.pcap", [2, 5, 10]),
        ("hesai_pandar128", SAMPLE_DIR / "hesai/hesai_BusyRoad.pcap", [1500, 3500, 7000]),
        ("hesai_xt32m1x", SAMPLE_DIR / "hesai/hesai_YEG3D_Zone1.pcap", [900, 2000, 4100]),
        ("livox_pcap", SAMPLE_DIR / "Livox/StaticCarIntersection_Livox-HAP.pcap", [2, 5, 10]),
        ("livox_lvx2", SAMPLE_DIR / "Livox/Outdoor_sampledata.lvx2", [2, 5, 10]),
    ]

    all_raw = []
    summaries_5 = []
    summaries_8 = []
    for path_name, infile, levels in benchmarks:
        for ms in levels:
            print(f"  [5-rep] {path_name} max_scans={ms}...")
            raw, summ = run_level(path_name, infile, ms, reps=5, phase="initial_5")
            all_raw.extend(raw)
            summaries_5.append(summ)
            if summ["internal_cv_pct"] > 15.0:
                print(f"    CV={summ['internal_cv_pct']:.2f}% > 15% -> rerunning with 8 reps...")
                raw8, summ8 = run_level(path_name, infile, ms, reps=8, phase="rerun_8")
                all_raw.extend(raw8)
                summaries_8.append(summ8)

    # Save raw timings CSV
    csv_path = OUT_DIR / "final_eval_timings.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_raw[0].keys()))
        writer.writeheader()
        writer.writerows(all_raw)

    # Save JSON summary
    summary_obj = {
        "specs": specs,
        "detection": det_rows,
        "baseline_v2_mismatches": baseline_mismatches,
        "ablation_match": {"ok": abl_ok, "message": abl_msg},
        "benchmarks_5rep": summaries_5,
        "benchmarks_8rep_reruns": summaries_8,
    }
    (OUT_DIR / "final_eval_summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")

    # Write markdown report
    lines = [
        "# Final Evaluation Report (`v0.3.0-rc1`)",
        "",
        "## 1. Environment, Commit & Library Versions",
        "",
        f"- **Tag / Commit:** `v0.3.0-rc1` (`{specs['commit']}`)",
        f"- **Package loaded from:** `{specs['package_file']}` (`{specs['package_version']}`)",
        f"- **OS:** `{specs['os']}`",
        f"- **CPU:** `{specs['processor']}` ({specs['physical_cores']} physical / {specs['logical_cores']} logical cores)",
        f"- **RAM:** `{specs['ram_total_gib']} GiB`",
        f"- **Python:** `{specs['python_version']}`",
        "- **Library versions:** " + ", ".join(f"`{k}` `{v}`" for k, v in specs["library_versions"].items()),
        "",
        "## 2. Baseline (`cleanup_baseline_v2`) & Detection Verification",
        "",
        f"- **Detection accuracy:** {sum(1 for r in det_rows if r['detected_vendor'] == r['true_vendor'])}/{len(det_rows)}",
        f"- **Point-array hash & header mismatches vs `cleanup_baseline_v2`:** {len(baseline_mismatches)}",
        f"- **Ablation CSV vs `cleanup_baseline_v2`:** {'PASS' if abl_ok else 'FAIL'} ({abl_msg})",
        "",
        "| # | File | True Vendor | Detected | Score (Conf %) | Runner-Up |",
        "|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(det_rows, 1):
        lines.append(f"| {i} | `{r['file']}` | {r['true_vendor']} | {r['detected_vendor']} | {r['score']:.2f} ({r['confidence_pct']:.2f}%) | {r['runner_up']} |")

    lines += [
        "",
        "## 3. Throughput & Peak Memory (5 Repeats, 1 Warm-Up Discarded)",
        "",
        "- Peak memory sampled via `psutil.Process.memory_info().rss` every 50 ms.",
        "- Raw timings saved to `evaluation/results_v0.3.0-rc1/final_eval_timings.csv`.",
        "",
        "| Path | File | `max_scans` | Points | Internal Mean ± Std (pts/s) | CV (%) | Wall Mean ± Std (pts/s) | Peak RSS Mean / Max (MiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries_5:
        lines.append(
            f"| `{s['path']}` | `{s['file']}` | {s['max_scans']:,} | {s['points']:,} | "
            f"{s['internal_mean_pts_s']:,.0f} ± {s['internal_std_pts_s']:,.0f} | {s['internal_cv_pct']:.2f}% | "
            f"{s['wall_mean_pts_s']:,.0f} ± {s['wall_std_pts_s']:,.0f} | "
            f"{s['peak_rss_mean_mib']:.1f} / {s['peak_rss_max_mib']:.1f} |"
        )

    if summaries_8:
        lines += [
            "",
            "## 4. 8-Repeat Reruns (Levels with Initial CV > 15%)",
            "",
            "| Path | File | `max_scans` | Points | Internal Mean ± Std (pts/s) | CV (%) | Wall Mean ± Std (pts/s) | Peak RSS Mean / Max (MiB) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for s in summaries_8:
            lines.append(
                f"| `{s['path']}` | `{s['file']}` | {s['max_scans']:,} | {s['points']:,} | "
                f"{s['internal_mean_pts_s']:,.0f} ± {s['internal_std_pts_s']:,.0f} | {s['internal_cv_pct']:.2f}% | "
                f"{s['wall_mean_pts_s']:,.0f} ± {s['wall_std_pts_s']:,.0f} | "
                f"{s['peak_rss_mean_mib']:.1f} / {s['peak_rss_max_mib']:.1f} |"
            )

    (OUT_DIR / "final_eval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Clean temp LAS slices/bench files created under results_v0.3.0-rc1
    import shutil
    shutil.rmtree(SLICE_DIR, ignore_errors=True)
    shutil.rmtree(BENCH_DIR, ignore_errors=True)
    print(f"Done. Wrote report to {OUT_DIR / 'final_eval_report.md'}")


if __name__ == "__main__":
    main()
