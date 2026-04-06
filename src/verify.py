# verify flink output

from __future__ import annotations

import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from common import OUTPUT_SCHEMA, load_flink_output, read_event_csv, save_json, to_abs


def compute_reference(input_csv: str, window_hours: int, spatial_col: str = "district") -> pd.DataFrame:
    """Compute the full batch reference counts over event_time windows."""
    if spatial_col not in {"district", "community_area"}:
        raise ValueError("spatial_col must be 'district' or 'community_area'")

    df = read_event_csv(input_csv)
    freq = f"{window_hours}h"
    df["window_start"] = df["event_time"].dt.floor(freq)
    df["window_end"] = df["window_start"] + pd.Timedelta(hours=window_hours)

    ref = (
        df.groupby(["window_start", "window_end", spatial_col], dropna=False)
        .size()
        .reset_index(name="incident_count")
        .rename(columns={spatial_col: "spatial_unit"})
    )
    ref["spatial_unit"] = ref["spatial_unit"].astype(str)
    return ref.sort_values(["window_start", "spatial_unit"]).reset_index(drop=True)


def compare_outputs(
    flink_output_dir: str,
    input_csv: str,
    window_hours: int,
    spatial_col: str = "district",
    tolerance_pct: float = 0.05,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Outer-join Flink and reference outputs so missing groups count as errors."""
    if tolerance_pct < 0:
        raise ValueError("tolerance_pct must be non-negative")

    flink_df = load_flink_output(flink_output_dir).rename(columns={"incident_count": "incident_count_flink"})
    ref_df = compute_reference(input_csv, window_hours, spatial_col).rename(columns={"incident_count": "incident_count_ref"})

    merged = ref_df.merge(
        flink_df,
        on=["window_start", "window_end", "spatial_unit"],
        how="outer",
    )

    merged["incident_count_ref"] = merged["incident_count_ref"].fillna(0).astype(int)
    merged["incident_count_flink"] = merged["incident_count_flink"].fillna(0).astype(int)
    merged["abs_diff"] = (merged["incident_count_flink"] - merged["incident_count_ref"]).abs()
    merged["diff_pct"] = merged["abs_diff"] / merged["incident_count_ref"].clip(lower=1)
    merged["missing_in_flink"] = (merged["incident_count_ref"] > 0) & (merged["incident_count_flink"] == 0)
    merged["extra_in_flink"] = (merged["incident_count_ref"] == 0) & (merged["incident_count_flink"] > 0)

    ref_total = int(merged["incident_count_ref"].sum())
    flink_total = int(merged["incident_count_flink"].sum())

    metrics: dict[str, Any] = {
        "window_hours": int(window_hours),
        "spatial_col": spatial_col,
        "union_rows": int(len(merged)),
        "reference_rows": int(len(ref_df)),
        "flink_rows": int(len(flink_df)),
        "exact_match_rate": float((merged["abs_diff"] == 0).mean()),
        "within_tolerance_rate": float((merged["diff_pct"] <= tolerance_pct).mean()),
        "missing_group_rate": float(merged["missing_in_flink"].mean()),
        "extra_group_rate": float(merged["extra_in_flink"].mean()),
        "max_abs_diff": int(merged["abs_diff"].max()) if len(merged) else 0,
        "mean_abs_diff": float(merged["abs_diff"].mean()) if len(merged) else 0.0,
        "reference_total_incidents": ref_total,
        "flink_total_incidents": flink_total,
        "capture_rate": float(flink_total / ref_total) if ref_total else 1.0,
        "tolerance_pct": float(tolerance_pct),
    }
    metrics["passed"] = bool(metrics["within_tolerance_rate"] >= 0.95)
    return merged, metrics


def verify(
    flink_output_dir: str,
    input_csv: str,
    window_hours: int,
    spatial_col: str = "district",
    tolerance_pct: float = 0.05,
    save_details_csv: str | None = None,
    save_metrics_json: str | None = None,
) -> bool:
    merged, metrics = compare_outputs(
        flink_output_dir=flink_output_dir,
        input_csv=input_csv,
        window_hours=window_hours,
        spatial_col=spatial_col,
        tolerance_pct=tolerance_pct,
    )

    print("=" * 72)
    print("Verification summary")
    print(f"Flink output : {to_abs(flink_output_dir)}")
    print(f"Input CSV: {to_abs(input_csv)}")
    print(f"Window size: {window_hours}h")
    print(f"Spatial unit: {spatial_col}")
    print("=" * 72)
    print(f"Union rows: {metrics['union_rows']:,}")
    print(f"Exact match rate: {metrics['exact_match_rate']:.1%}")
    print(f"Within {tolerance_pct:.0%} tolerance: {metrics['within_tolerance_rate']:.1%}")
    print(f"Capture rate: {metrics['capture_rate']:.1%}")
    print(f"Missing group rate: {metrics['missing_group_rate']:.1%}")
    print(f"Extra group rate: {metrics['extra_group_rate']:.1%}")
    print(f"Max absolute difference: {metrics['max_abs_diff']:,}")
    print(f"Mean absolute difference: {metrics['mean_abs_diff']:.3f}")
    print(f"Verification {'PASSED' if metrics['passed'] else 'FAILED'}")

    if save_details_csv:
        details_path = to_abs(save_details_csv)
        details_path.parent.mkdir(parents=True, exist_ok=True)
        merged.sort_values(["window_start", "spatial_unit"]).to_csv(details_path, index=False)
        print(f"Saved detailed comparison to {details_path}")

    if save_metrics_json:
        json_path = save_json(metrics, save_metrics_json)
        print(f"Saved metrics JSON to {json_path}")

    worst = merged.sort_values(["diff_pct", "abs_diff"], ascending=[False, False]).head(10)
    if len(worst):
        print("\nTop mismatches:")
        cols = ["window_start", "spatial_unit", "incident_count_ref", "incident_count_flink", "abs_diff", "diff_pct"]
        print(worst[cols].to_string(index=False))

    return bool(metrics["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify Flink output against pandas reference")
    parser.add_argument("--flink-output", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--window-hours", type=int, required=True)
    parser.add_argument("--spatial-col", choices=["district", "community_area"], default="district")
    parser.add_argument("--tolerance-pct", type=float, default=0.05)
    parser.add_argument("--save-details-csv")
    parser.add_argument("--save-metrics-json")
    args = parser.parse_args()

    ok = verify(
        flink_output_dir=args.flink_output,
        input_csv=args.input,
        window_hours=args.window_hours,
        spatial_col=args.spatial_col,
        tolerance_pct=args.tolerance_pct,
        save_details_csv=args.save_details_csv,
        save_metrics_json=args.save_metrics_json,
    )
    raise SystemExit(0 if ok else 1)
