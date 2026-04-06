# run experiments

from __future__ import annotations

import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

from common import LOGS_DIR, PROJECT_ROOT, REPLAY_DEFAULT, RESULTS_DIR, ensure_dirs, save_json, to_abs
from verify import compare_outputs

CONFIGS = [
    # Group A: window-size tradeoff
    {"group": "window", "label": "win1h_wm30_dist", "window_hours": 1, "watermark_minutes": 30, "spatial_col": "district"},
    {"group": "window", "label": "win6h_wm30_dist", "window_hours": 6, "watermark_minutes": 30, "spatial_col": "district"},
    {"group": "window", "label": "win24h_wm30_dist", "window_hours": 24, "watermark_minutes": 30, "spatial_col": "district"},
    # Group B: watermark sensitivity
    {"group": "watermark", "label": "win6h_wm0_dist", "window_hours": 6, "watermark_minutes": 0, "spatial_col": "district"},
    {"group": "watermark", "label": "win6h_wm120_dist", "window_hours": 6, "watermark_minutes": 120, "spatial_col": "district"},
    # Group C: spatial granularity
    {"group": "spatial", "label": "win6h_wm30_comm", "window_hours": 6, "watermark_minutes": 30, "spatial_col": "community_area"},
]


def run_one(cfg: dict[str, Any], input_csv: str, parallelism: int = 1) -> dict[str, Any]:
    label = cfg["label"]
    output_dir = to_abs(RESULTS_DIR / label)
    log_file = to_abs(LOGS_DIR / f"{label}.log")
    ensure_dirs(output_dir.parent, log_file.parent)

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "src" / "flink_pipeline.py"),
        "--input",
        str(to_abs(input_csv)),
        "--output",
        str(output_dir),
        "--window-hours",
        str(cfg["window_hours"]),
        "--watermark-minutes",
        str(cfg["watermark_minutes"]),
        "--spatial-col",
        str(cfg["spatial_col"]),
        "--parallelism",
        str(parallelism),
    ]

    print(f"\n[{label}] Starting experiment ...")
    t0 = time.perf_counter()
    with open(log_file, "w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, text=True)
    elapsed = round(time.perf_counter() - t0, 2)
    success = proc.returncode == 0
    print(f"[{label}] {'Finished' if success else 'Failed'} in {elapsed:.2f}s | log: {log_file}")

    return {
        **cfg,
        "input_csv": str(to_abs(input_csv)),
        "output_dir": str(output_dir),
        "log_file": str(log_file),
        "elapsed_s": elapsed,
        "success": success,
        "return_code": proc.returncode,
    }


def verify_one(run_result: dict[str, Any], tolerance_pct: float = 0.05) -> dict[str, Any]:
    if not run_result["success"]:
        return {
            **run_result,
            "passed": False,
            "exact_match_rate": None,
            "within_tolerance_rate": None,
            "capture_rate": None,
            "missing_group_rate": None,
            "extra_group_rate": None,
        }

    try:
        _, metrics = compare_outputs(
            flink_output_dir=run_result["output_dir"],
            input_csv=run_result["input_csv"],
            window_hours=run_result["window_hours"],
            spatial_col=run_result["spatial_col"],
            tolerance_pct=tolerance_pct,
        )
        return {**run_result, **metrics}
    except Exception as exc:
        return {**run_result, "passed": False, "verification_error": str(exc)}


def run_all(input_csv: str = str(REPLAY_DEFAULT), parallelism: int = 1, tolerance_pct: float = 0.05) -> pd.DataFrame:
    ensure_dirs(RESULTS_DIR, LOGS_DIR)
    input_abs = to_abs(input_csv)
    if not input_abs.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_abs}. Run preprocess.py first."
        )

    run_results = [run_one(cfg, str(input_abs), parallelism=parallelism) for cfg in CONFIGS]
    full_results = [verify_one(r, tolerance_pct=tolerance_pct) for r in run_results]
    df = pd.DataFrame(full_results)

    summary_csv = to_abs(RESULTS_DIR / "experiment_summary.csv")
    df.to_csv(summary_csv, index=False)
    save_json(full_results, RESULTS_DIR / "experiment_summary.json")

    print("\n" + "=" * 96)
    print("EXPERIMENT SUMMARY")
    print("=" * 96)
    cols = [
        "label",
        "group",
        "window_hours",
        "watermark_minutes",
        "spatial_col",
        "elapsed_s",
        "success",
        "passed",
        "capture_rate",
        "exact_match_rate",
        "within_tolerance_rate",
    ]
    display = df[cols].copy()
    for c in ["capture_rate", "exact_match_rate", "within_tolerance_rate"]:
        if c in display:
            display[c] = display[c].map(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A")
    print(display.to_string(index=False))

    print(f"\nSaved summary CSV to {summary_csv}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all Flink experiment configurations")
    parser.add_argument("--input", default=str(REPLAY_DEFAULT), help="Replay CSV. Use the out-of-order replay file by default.")
    parser.add_argument("--parallelism", type=int, default=1)
    parser.add_argument("--tolerance-pct", type=float, default=0.05)
    args = parser.parse_args()

    run_all(input_csv=args.input, parallelism=args.parallelism, tolerance_pct=args.tolerance_pct)
