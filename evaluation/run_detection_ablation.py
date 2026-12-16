#!/usr/bin/env python3
"""
Detection ablation study for lidar-converter (recreated standalone script).

NOTE: Recreated from the temporary stdin script used during the v-paper-freeze
evaluation; parameterized with CLI arguments and zero hardcoded personal paths.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from Lidar_Converter.detector import VendorDetector

SIGNALS = [
    ("extension", 0.5),
    ("magic_bytes", 3.0),
    ("companion_files", 2.5),
    ("udp_port", 3.5),
    ("packet_structure", 3.0),
    ("packet_size", 2.0),
]


def run_ablation(sample_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        p for p in sample_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pcap", ".lvx2"}
    )
    if not files:
        raise FileNotFoundError(f"No .pcap or .lvx2 files found under {sample_dir}")

    det = VendorDetector()
    vendors = list(det.vendor_patterns.keys())
    weights = dict(SIGNALS)

    file_signals = []
    for p in files:
        info = {"detection_methods": []}
        s_ext = det._check_extension_scored(p, info)
        s_mag = det._check_magic_bytes_scored(p, info)
        s_cmp = det._check_companion_files_scored(p, info)
        if p.suffix.lower() == ".pcap":
            s_udp = det._check_udp_port_scored(p, info)
            s_pst = det._check_packet_structure_scored(p, info)
            s_psz = det._check_packet_size_scored(p, info)
        else:
            s_udp, s_pst, s_psz = {}, {}, {}

        file_signals.append({
            "file": p.name,
            "true_vendor": p.parent.name.lower(),
            "signals": {
                "extension": s_ext,
                "magic_bytes": s_mag,
                "companion_files": s_cmp,
                "udp_port": s_udp,
                "packet_structure": s_pst,
                "packet_size": s_psz,
            },
        })

    configs = [
        ("all_6_signals", [s for s, _ in SIGNALS]),
        ("minus_extension", [s for s, _ in SIGNALS if s != "extension"]),
        ("minus_magic_bytes", [s for s, _ in SIGNALS if s != "magic_bytes"]),
        ("minus_companion_files", [s for s, _ in SIGNALS if s != "companion_files"]),
        ("minus_udp_port", [s for s, _ in SIGNALS if s != "udp_port"]),
        ("minus_packet_structure", [s for s, _ in SIGNALS if s != "packet_structure"]),
        ("minus_packet_size", [s for s, _ in SIGNALS if s != "packet_size"]),
        ("extension_only", ["extension"]),
        ("magic_bytes_only", ["magic_bytes"]),
    ]

    csv_rows = []
    for cfg_name, active in configs:
        for item in file_signals:
            scores = {v: 0.0 for v in vendors}
            for s_name in active:
                w = weights[s_name]
                for v, val in item["signals"][s_name].items():
                    scores[v] += val * w
            ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            top_v, top_s = ordered[0]
            ru_v, ru_s = ordered[1]
            margin = round(top_s - ru_s, 4)

            if top_s < 2.0:
                status, detected = "undetected", "NULL"
            elif top_v == item["true_vendor"]:
                status, detected = "correct", top_v
            else:
                status, detected = "wrong", top_v

            csv_rows.append({
                "config": cfg_name,
                "file": item["file"],
                "true_vendor": item["true_vendor"],
                "detected_vendor": detected,
                "status": status,
                "top_vendor": top_v,
                "top_score": round(top_s, 4),
                "runner_up_vendor": ru_v,
                "runner_up_score": round(ru_s, 4),
                "margin": margin,
            })

    csv_out = output_dir / "detection_ablation.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Wrote {len(csv_rows)} rows to {csv_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vendor detection ablation study.")
    parser.add_argument("--sample-dir", type=Path, default=Path("Lidar_Converter/Sample_Data"))
    parser.add_argument("--output-dir", type=Path, default=Path("Lidar_Converter/Output"))
    args = parser.parse_args()
    run_ablation(args.sample_dir, args.output_dir)


if __name__ == "__main__":
    main()
