# run sensitivity experiments

from __future__ import annotations

import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import argparse
from typing import Any

import pandas as pd

from common import (
    DATA_DIR,
    LOGS_DIR,
    RAW_DEFAULT,
    RESULTS_DIR,
    SCHEMA,
    ensure_dirs,
    save_json,
    to_abs,
    write_event_csv,
)
from experiments import run_one, verify_one
from preprocess import clean_raw_data, simulate_arrival_order

FIXED_WINDOW_HOURS = 6
FIXED_WATERMARK_MINUTES = 30
FIXED_SPATIAL_COL = "district"

DEFAULT_LATE_FRACTIONS = [0.05, 0.15, 0.30]
DEFAULT_MAX_DELAYS = [30, 60, 180, 360]


def fraction_tag(value: float) -> str:
    return f"{int(round(value * 100)):02d}"


def build_late_fraction_configs(max_delay_minutes: int = 180) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for late_fraction in DEFAULT_LATE_FRACTIONS:
        configs.append(
            {
                "group": "late_fraction",
                "label": f"latefrac_{fraction_tag(late_fraction)}_delay{max_delay_minutes}m_win6h_wm30_dist",
                "window_hours": FIXED_WINDOW_HOURS,
                "watermark_minutes": FIXED_WATERMARK_MINUTES,
                "spatial_col": FIXED_SPATIAL_COL,
                "late_fraction": late_fraction,
                "max_delay_minutes": max_delay_minutes,
                "sweep_value": late_fraction,
            }
        )
    return configs


def build_delay_configs(late_fraction: float = 0.15) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for max_delay_minutes in DEFAULT_MAX_DELAYS:
        configs.append(
            {
                "group": "delay_severity",
                "label": f"delay_{max_delay_minutes}m_latefrac_{fraction_tag(late_fraction)}_win6h_wm30_dist",
                "window_hours": FIXED_WINDOW_HOURS,
                "watermark_minutes": FIXED_WATERMARK_MINUTES,
                "spatial_col": FIXED_SPATIAL_COL,
                "late_fraction": late_fraction,
                "max_delay_minutes": max_delay_minutes,
                "sweep_value": max_delay_minutes,
            }
        )
    return configs


def generate_replay_variant(
    base_df: pd.DataFrame,
    replay_output: str | Path,
    ordered_output: str | Path,
    late_fraction: float,
    max_delay_minutes: int,
    seed: int,
) -> dict[str, Any]:
    ordered_df, replay_df = simulate_arrival_order(
        base_df,
        late_fraction=late_fraction,
        max_delay_minutes=max_delay_minutes,
        seed=seed,
    )

    replay_output = to_abs(replay_output)
    ordered_output = to_abs(ordered_output)
    ensure_dirs(replay_output.parent, ordered_output.parent)

    ordered_path = write_event_csv(ordered_df, ordered_output)
    replay_path = write_event_csv(replay_df[SCHEMA], replay_output)

    metadata_path = replay_output.with_name(f"{replay_output.stem}_metadata.csv")
    replay_df[["event_time", "arrival_time", "arrival_delay_minutes"]].to_csv(
        metadata_path,
        index=False,
    )

    realized_late_fraction = float((replay_df["arrival_delay_minutes"] > 0).mean()) if len(replay_df) else 0.0
    realized_max_delay = int(replay_df["arrival_delay_minutes"].max()) if len(replay_df) else 0
    mean_delay_minutes = float(replay_df["arrival_delay_minutes"].mean()) if len(replay_df) else 0.0

    return {
        "ordered_path": str(ordered_path),
        "replay_path": str(replay_path),
        "metadata_path": str(metadata_path),
        "realized_late_fraction": realized_late_fraction,
        "realized_max_delay_minutes": realized_max_delay,
        "mean_delay_minutes": mean_delay_minutes,
        "input_rows": int(len(replay_df)),
    }


def run_variant(
    cfg: dict[str, Any],
    base_df: pd.DataFrame,
    replay_dir: str | Path,
    parallelism: int,
    tolerance_pct: float,
    seed: int,
) -> dict[str, Any]:
    replay_dir = to_abs(replay_dir)
    ensure_dirs(replay_dir, RESULTS_DIR, LOGS_DIR)

    ordered_output = replay_dir / f"{cfg['label']}_ordered.csv"
    replay_output = replay_dir / f"{cfg['label']}_replay.csv"

    generation_info = generate_replay_variant(
        base_df=base_df,
        replay_output=replay_output,
        ordered_output=ordered_output,
        late_fraction=cfg["late_fraction"],
        max_delay_minutes=cfg["max_delay_minutes"],
        seed=seed,
    )

    run_result = run_one(cfg, input_csv=generation_info["replay_path"], parallelism=parallelism)
    run_result.update(generation_info)
    run_result.update(
        {
            "seed": int(seed),
            "requested_late_fraction": float(cfg["late_fraction"]),
            "requested_max_delay_minutes": int(cfg["max_delay_minutes"]),
            "sweep_value": cfg["sweep_value"],
        }
    )
    return verify_one(run_result, tolerance_pct=tolerance_pct)


def run_all(
    raw_path: str = str(RAW_DEFAULT),
    year: int = 2024,
    parallelism: int = 1,
    tolerance_pct: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    raw_abs = to_abs(raw_path)
    if not raw_abs.exists():
        raise FileNotFoundError(
            f"Raw input file not found: {raw_abs}. Download or place the raw Chicago crime CSV first."
        )

    replay_dir = DATA_DIR / "sensitivity_replays"
    summary_dir = RESULTS_DIR / "sensitivity"
    ensure_dirs(replay_dir, summary_dir, RESULTS_DIR, LOGS_DIR)

    print("Loading and cleaning the base dataset once for all sensitivity runs ...")
    base_df = clean_raw_data(raw_abs, start_year=year, end_year=year)

    configs = build_late_fraction_configs() + build_delay_configs()
    results = [
        run_variant(
            cfg=cfg,
            base_df=base_df,
            replay_dir=replay_dir,
            parallelism=parallelism,
            tolerance_pct=tolerance_pct,
            seed=seed,
        )
        for cfg in configs
    ]

    df = pd.DataFrame(results)
    df = df.sort_values(["group", "sweep_value"]).reset_index(drop=True)

    combined_csv = to_abs(summary_dir / "disorder_sensitivity_summary.csv")
    late_fraction_csv = to_abs(summary_dir / "late_fraction_sensitivity.csv")
    delay_csv = to_abs(summary_dir / "delay_severity_sensitivity.csv")

    df.to_csv(combined_csv, index=False)
    df[df["group"] == "late_fraction"].to_csv(late_fraction_csv, index=False)
    df[df["group"] == "delay_severity"].to_csv(delay_csv, index=False)
    save_json(results, summary_dir / "disorder_sensitivity_summary.json")

    print("\n" + "=" * 112)
    print("DISORDER SENSITIVITY SUMMARY")
    print("=" * 112)
    cols = [
        "label",
        "group",
        "requested_late_fraction",
        "requested_max_delay_minutes",
        "capture_rate",
        "missing_group_rate",
        "exact_match_rate",
        "within_tolerance_rate",
        "success",
        "passed",
    ]
    display = df[cols].copy()
    for c in ["capture_rate", "missing_group_rate", "exact_match_rate", "within_tolerance_rate"]:
        display[c] = display[c].map(lambda x: f"{x:.1%}" if pd.notna(x) else "N/A")
    print(display.to_string(index=False))

    print(f"\nSaved combined summary to {combined_csv}")
    print(f"Saved late-fraction summary to {late_fraction_csv}")
    print(f"Saved delay-severity summary to {delay_csv}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run late-fraction and delay-severity sensitivity experiments")
    parser.add_argument("--raw", default=str(RAW_DEFAULT), help="Raw Chicago crime CSV")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--parallelism", type=int, default=1)
    parser.add_argument("--tolerance-pct", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_all(
        raw_path=args.raw,
        year=args.year,
        parallelism=args.parallelism,
        tolerance_pct=args.tolerance_pct,
        seed=args.seed,
    )
