#!/usr/bin/env python3
"""
Part 2 follow-up benchmark on tag v0.3.0-rc1.

- Whole-process-tree peak RSS (parent + recursive children), sampled every 50 ms.
- Adds a ~10M-point level for each of the 6 decoder paths (1 warm-up + 5 repeats).
- Also measures the 3 earlier levels with the validated whole-tree RSS sampler.
- Reports median, IQR, mean, std, min, max, n over ALL measured runs (no drops/replacements).
- Records mains power, Windows power plan, and background processes > 5% CPU.
- Writes to evaluation/results_v0.3.0-rc1/followup_*.{csv,json,md}.
"""

import csv
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil

REPO = Path(__file__).resolve().parent.parent
SAMPLE_DIR = REPO / "Lidar_Converter" / "Sample_Data"
OUT_DIR = REPO / "evaluation" / "results_v0.3.0-rc1"
BENCH_DIR = OUT_DIR / "_tmp_followup_bench"


def snapshot_high_cpu(threshold: float = 5.0) -> list[dict]:
    procs = []
    for p in psutil.process_iter(["pid", "name"]):
        try:
            p.cpu_percent(None)
            procs.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    time.sleep(1.0)
    high = []
    for p in procs:
        try:
            c = p.cpu_percent(None)
            if c > threshold and p.info["name"] not in ("System Idle Process", ""):
                high.append({"pid": p.pid, "name": p.info["name"], "cpu_pct": round(c, 1)})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return sorted(high, key=lambda x: x["cpu_pct"], reverse=True)


def run_with_tree_rss(cmd: list[str]) -> tuple[int, str, str, float, float]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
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
    wall_s = time.perf_counter() - t0
    return proc.returncode, stdout, stderr, wall_s, peak_bytes / (1024 ** 2)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    bat = psutil.sensors_battery()
    power_plan = subprocess.check_output(["powercfg", "/getactivescheme"], text=True).strip()
    high_cpu_start = snapshot_high_cpu(5.0)
    env = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True).strip(),
        "mains_power": bool(bat.power_plugged) if bat else "Desktop/NoBattery",
        "battery_pct": bat.percent if bat else None,
        "power_plan": power_plan,
        "bg_cpu_gt_5pct_start": high_cpu_start,
    }
    print(f"ENV: mains={env['mains_power']} plan={power_plan} high_cpu_start={high_cpu_start}")

    benchmarks = [
        ("ouster", SAMPLE_DIR / "ouster/Urban_Drive_.pcap", [1, 3, 5, 47]),
        ("velodyne", SAMPLE_DIR / "Velodyne/OfficeWalking_Velodyne-VLS128.pcap", [2, 5, 10, 89]),
        ("livox_pcap", SAMPLE_DIR / "Livox/StaticCarIntersection_Livox-HAP.pcap", [2, 5, 10, 100]),
        ("livox_lvx2", SAMPLE_DIR / "Livox/Outdoor_sampledata.lvx2", [2, 5, 10, 100]),
        ("hesai_pandar128", SAMPLE_DIR / "hesai/hesai_BusyRoad.pcap", [1500, 3500, 7000, 60000]),
        ("hesai_xt32m1x", SAMPLE_DIR / "hesai/hesai_YEG3D_Zone1.pcap", [900, 2000, 4100, 41000]),
    ]

    raw_rows = []
    summaries = []
    csv_path = OUT_DIR / "followup_timings.csv"

    for path_name, infile, levels in benchmarks:
        for ms in levels:
            print(f"Running {path_name} max_scans={ms} (1 warmup + 5 reps)...", flush=True)
            out_las = str(BENCH_DIR / f"{path_name}_{ms}.las")
            cmd = [
                sys.executable, "-m", "Lidar_Converter.cli",
                "--output-format", "json",
                "convert", str(infile), "-o", out_las, "--max-scans", str(ms),
            ]
            pts_l, int_t_l, wall_t_l, int_tput, wall_tput, rss_l = [], [], [], [], [], []
            for rep in range(0, 6):
                rc, stdout, stderr, wall_t, peak_mib = run_with_tree_rss(cmd)
                if rc != 0:
                    raw_rows.append({
                        "path": path_name, "level": ms, "run_index": rep, "is_warmup": rep == 0,
                        "status": f"ERR({rc})", "points": 0, "internal_s": 0.0,
                        "wall_s": round(wall_t, 6), "internal_pts_s": 0.0, "wall_pts_s": 0.0,
                        "peak_mib": round(peak_mib, 2),
                    })
                    print(f"  rep={rep} ERROR rc={rc}: {stderr[:120]}", flush=True)
                    continue
                data = json.loads(stdout[stdout.rfind("{"):])
                pts = data.get("points_converted", 0)
                int_t = data.get("conversion_time", wall_t)
                ipps = pts / int_t if int_t > 0 else 0.0
                wpps = pts / wall_t if wall_t > 0 else 0.0
                raw_rows.append({
                    "path": path_name, "level": ms, "run_index": rep, "is_warmup": rep == 0,
                    "status": "OK", "points": pts,
                    "internal_s": round(int_t, 6), "wall_s": round(wall_t, 6),
                    "internal_pts_s": round(ipps, 2), "wall_pts_s": round(wpps, 2),
                    "peak_mib": round(peak_mib, 2),
                })
                if rep > 0:
                    pts_l.append(pts)
                    int_t_l.append(int_t)
                    wall_t_l.append(wall_t)
                    int_tput.append(ipps)
                    wall_tput.append(wpps)
                    rss_l.append(peak_mib)
                print(f"  rep={rep}{' (warmup)' if rep==0 else ''}: pts={pts:,} int={int_t:.2f}s wall={wall_t:.2f}s peak={peak_mib:.1f} MiB", flush=True)

            # Remove temp LAS immediately to keep disk space low
            Path(out_las).unlink(missing_ok=True)

            # Flush CSV progressively
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
                w.writeheader()
                w.writerows(raw_rows)

            if int_tput:
                arr = np.asarray(int_tput, dtype=np.float64)
                warr = np.asarray(wall_tput, dtype=np.float64)
                rarr = np.asarray(rss_l, dtype=np.float64)
                q25, q50, q75 = np.percentile(arr, [25, 50, 75])
                summaries.append({
                    "path": path_name, "file": infile.name, "level": ms, "n": len(arr),
                    "points": int(np.mean(pts_l)),
                    "int_median": round(float(q50), 1), "int_iqr": round(float(q75 - q25), 1),
                    "int_mean": round(float(arr.mean()), 1), "int_std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 1),
                    "int_min": round(float(arr.min()), 1), "int_max": round(float(arr.max()), 1),
                    "wall_median": round(float(np.median(warr)), 1), "wall_mean": round(float(warr.mean()), 1),
                    "rss_median_mib": round(float(np.median(rarr)), 1),
                    "rss_mean_mib": round(float(rarr.mean()), 1),
                    "rss_max_mib": round(float(rarr.max()), 1),
                })

    high_cpu_end = snapshot_high_cpu(5.0)
    env["bg_cpu_gt_5pct_end"] = high_cpu_end

    (OUT_DIR / "followup_summary.json").write_text(json.dumps({"env": env, "summaries": summaries}, indent=2), encoding="utf-8")

    lines = [
        "# Benchmark Follow-Up Report (`v0.3.0-rc1`)",
        "",
        "## 1. Environment",
        "",
        f"- **Commit:** `{env['commit']}`",
        f"- **Mains power:** `{env['mains_power']}` (battery: `{env['battery_pct']}%`)",
        f"- **Windows power plan:** `{env['power_plan']}`",
        f"- **Background processes > 5% CPU (start):** `{env['bg_cpu_gt_5pct_start']}`",
        f"- **Background processes > 5% CPU (end):** `{env['bg_cpu_gt_5pct_end']}`",
        "- **RSS sampler:** Whole process tree (`parent + children(recursive=True)`), 50 ms interval; validated with a 500 MiB allocation (`14.6 MiB -> 514.6 MiB`, delta `500.0 MiB`).",
        "",
        "## 2. Per-Level Statistics (All Measured Runs, No Drops)",
        "",
        "| Path | `max_scans` | `n` | Points | Int Median (pts/s) | Int IQR | Int Mean ± Std | Int Min – Max | Wall Median (pts/s) | Peak RSS Median / Max (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s['path']}` | {s['level']:,} | {s['n']} | {s['points']:,} | "
            f"{s['int_median']:,.0f} | {s['int_iqr']:,.0f} | "
            f"{s['int_mean']:,.0f} ± {s['int_std']:,.0f} | "
            f"{s['int_min']:,.0f} – {s['int_max']:,.0f} | "
            f"{s['wall_median']:,.0f} | {s['rss_median_mib']:.1f} / {s['rss_max_mib']:.1f} |"
        )
    (OUT_DIR / "followup_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    shutil.rmtree(BENCH_DIR, ignore_errors=True)
    print("FOLLOWUP DONE.")


if __name__ == "__main__":
    main()
