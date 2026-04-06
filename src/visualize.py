# generate figures for all

from __future__ import annotations

import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
import argparse
from pathlib import Path

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES_DIR, RESULTS_DIR, jaccard, load_flink_output, to_abs, top_k_sets_by_window

matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def save(fig: plt.Figure, path: str | Path) -> None:
    out_path = to_abs(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def load_summary(results_dir: str | Path) -> pd.DataFrame:
    summary_path = to_abs(Path(results_dir) / "experiment_summary.csv")
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Could not find {summary_path}. Run experiments.py first."
        )
    return pd.read_csv(summary_path)


def load_result(results_dir: str | Path, label: str) -> pd.DataFrame:
    return load_flink_output(Path(results_dir) / label)


def consecutive_topk_jaccard(df: pd.DataFrame, k: int = 5) -> float:
    topk = top_k_sets_by_window(df, k=k)
    if len(topk) <= 1:
        return 1.0
    scores = []
    for i in range(1, len(topk)):
        scores.append(jaccard(topk.loc[i - 1, "top_k"], topk.loc[i, "top_k"]))
    return float(np.mean(scores))


def top1_turnover_rate(df: pd.DataFrame) -> float:
    winners = (
        df.sort_values(["window_start", "incident_count", "spatial_unit"], ascending=[True, False, True])
        .groupby("window_start")
        .first()
        .reset_index()["spatial_unit"]
        .tolist()
    )
    if len(winners) <= 1:
        return 0.0
    changes = sum(curr != prev for prev, curr in zip(winners[:-1], winners[1:]))
    return changes / (len(winners) - 1)


def fig1_timeseries(results_dir: str | Path, figures_dir: str | Path) -> None:
    df = load_result(results_dir, "win6h_wm30_dist")
    top10 = df.groupby("spatial_unit")["incident_count"].sum().nlargest(10).index.tolist()
    df_top = df[df["spatial_unit"].isin(top10)]

    fig, ax = plt.subplots(figsize=(11, 5))
    for unit in top10:
        chunk = df_top[df_top["spatial_unit"] == unit].sort_values("window_start")
        ax.plot(chunk["window_start"], chunk["incident_count"], linewidth=1.1, marker=".", markersize=2, label=f"District {unit}")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=40, ha="right")
    ax.set_title("Top-10 Crime Hotspot Districts Over Time")
    ax.set_xlabel("Window start")
    ax.set_ylabel("Incidents per 6-hour window")
    ax.grid(True, alpha=0.25)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    save(fig, Path(figures_dir) / "fig1_hotspot_timeseries.pdf")


def fig2_window_tradeoff(results_dir: str | Path, figures_dir: str | Path) -> None:
    configs = [
        ("win1h_wm30_dist", "1h"),
        ("win6h_wm30_dist", "6h"),
        ("win24h_wm30_dist", "24h"),
    ]

    rows = []
    for label, display in configs:
        df = load_result(results_dir, label)
        total_by_window = df.groupby("window_start")["incident_count"].sum()
        rows.append(
            {
                "config": display,
                "windows": int(total_by_window.shape[0]),
                "top1_turnover": top1_turnover_rate(df),
                "top5_jaccard": consecutive_topk_jaccard(df, k=5),
            }
        )

    summary = pd.DataFrame(rows)
    x = np.arange(len(summary))
    width = 0.6

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    axes[0].bar(x, summary["windows"], width=width)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(summary["config"])
    axes[0].set_title("Number of updates")
    axes[0].set_ylabel("Window count")
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].bar(x, summary["top1_turnover"], width=width)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(summary["config"])
    axes[1].set_title("Top-1 turnover rate")
    axes[1].set_ylabel("Rate")
    axes[1].set_ylim(0, 1)
    axes[1].grid(True, axis="y", alpha=0.25)

    axes[2].bar(x, summary["top5_jaccard"], width=width)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(summary["config"])
    axes[2].set_title("Consecutive Top-5 Jaccard")
    axes[2].set_ylabel("Similarity")
    axes[2].set_ylim(0, 1)
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Window-size tradeoff: responsiveness versus stability", fontweight="bold")
    fig.tight_layout()
    save(fig, Path(figures_dir) / "fig2_window_tradeoff.pdf")


def fig3_watermark_sensitivity(results_dir: str | Path, figures_dir: str | Path) -> None:
    summary = load_summary(results_dir)
    subset = summary[summary["label"].isin(["win6h_wm0_dist", "win6h_wm30_dist", "win6h_wm120_dist"])].copy()
    subset["config"] = subset["watermark_minutes"].map({0: "0m", 30: "30m", 120: "120m"})
    subset = subset.sort_values("watermark_minutes")

    x = np.arange(len(subset))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))

    axes[0].bar(x, subset["capture_rate"])
    axes[0].set_title("Capture rate")
    axes[0].set_ylabel("Flink total / reference total")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(subset["config"])
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].bar(x, subset["within_tolerance_rate"])
    axes[1].set_title("Within-5% agreement")
    axes[1].set_ylabel("Rate")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(subset["config"])
    axes[1].grid(True, axis="y", alpha=0.25)

    axes[2].bar(x, subset["exact_match_rate"])
    axes[2].set_title("Exact match rate")
    axes[2].set_ylabel("Rate")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(subset["config"])
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.suptitle("Watermark sensitivity under out-of-order replay", fontweight="bold")
    fig.tight_layout()
    save(fig, Path(figures_dir) / "fig3_watermark_sensitivity.pdf")


def fig3_missing_group_zoom(results_dir: str | Path, figures_dir: str | Path) -> None:
    """Optional appendix figure showing the very small missing-group differences."""
    summary = load_summary(results_dir)
    subset = summary[summary["label"].isin(["win6h_wm0_dist", "win6h_wm30_dist", "win6h_wm120_dist"])].copy()
    subset["config"] = subset["watermark_minutes"].map({0: "0m", 30: "30m", 120: "120m"})
    subset = subset.sort_values("watermark_minutes")

    x = np.arange(len(subset))
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.bar(x, subset["missing_group_rate"])
    ax.set_title("Missing group rate (zoomed)")
    ax.set_ylabel("Rate")
    upper = max(float(subset["missing_group_rate"].max()) * 1.25, 0.001)
    ax.set_ylim(0, upper)
    ax.set_xticks(x)
    ax.set_xticklabels(subset["config"])
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, Path(figures_dir) / "fig3_missing_group_zoom.pdf")


def fig4_spatial_comparison(results_dir: str | Path, figures_dir: str | Path) -> None:
    configs = [
        ("win6h_wm30_dist", "District"),
        ("win6h_wm30_comm", "Community area"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (label, title) in zip(axes, configs):
        df = load_result(results_dir, label)
        totals = df.groupby("spatial_unit")["incident_count"].sum().nlargest(15)
        ax.bar(range(len(totals)), totals.values)
        ax.set_xticks(range(len(totals)))
        ax.set_xticklabels(totals.index, rotation=50, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_ylabel("Total incidents")
        ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Spatial granularity comparison", fontweight="bold")
    fig.tight_layout()
    save(fig, Path(figures_dir) / "fig4_spatial_comparison.pdf")


def fig5_heatmap(results_dir: str | Path, figures_dir: str | Path) -> None:
    df = load_result(results_dir, "win6h_wm30_dist")
    top10 = df.groupby("spatial_unit")["incident_count"].sum().nlargest(10).index.tolist()
    df = df[df["spatial_unit"].isin(top10)].copy()
    df["month"] = df["window_start"].dt.to_period("M")

    pivot = df.groupby(["month", "spatial_unit"])["incident_count"].sum().unstack(fill_value=0)
    pivot = pivot[[unit for unit in top10 if unit in pivot.columns]]
    pivot.index = pivot.index.astype(str)

    fig, ax = plt.subplots(figsize=(13, 5))
    im = ax.imshow(pivot.T.values, aspect="auto", interpolation="nearest", cmap="YlOrRd")
    fig.colorbar(im, ax=ax, label="Incident count")
    ax.set_xticks(range(len(pivot.index)))
    ax.set_xticklabels(pivot.index, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(pivot.columns)))
    ax.set_yticklabels([f"District {c}" for c in pivot.columns])
    ax.set_title("Monthly heatmap of top hotspot districts")
    ax.set_xlabel("Month")
    fig.tight_layout()
    save(fig, Path(figures_dir) / "fig5_heatmap.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate project figures")
    parser.add_argument("--results", default=str(RESULTS_DIR))
    parser.add_argument("--figures", default=str(FIGURES_DIR))
    parser.add_argument(
        "--with-missing-zoom",
        action="store_true",
        help="Also generate an appendix figure with a zoomed missing-group axis for Figure 3.",
    )
    args = parser.parse_args()

    results_dir = args.results
    figures_dir = args.figures
    Path(to_abs(figures_dir)).mkdir(parents=True, exist_ok=True)

    fig1_timeseries(results_dir, figures_dir)
    fig2_window_tradeoff(results_dir, figures_dir)
    fig3_watermark_sensitivity(results_dir, figures_dir)
    if args.with_missing_zoom:
        fig3_missing_group_zoom(results_dir, figures_dir)
    fig4_spatial_comparison(results_dir, figures_dir)
    fig5_heatmap(results_dir, figures_dir)
    print("All figures generated.")
