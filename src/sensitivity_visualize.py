# sensiivity figures
from __future__ import annotations

import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import argparse

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES_DIR, RESULTS_DIR, to_abs

matplotlib.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 180,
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
    summary_path = to_abs(Path(results_dir) / "sensitivity" / "disorder_sensitivity_summary.csv")
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Could not find {summary_path}. Run sensitivity_experiments.py first."
        )
    return pd.read_csv(summary_path)


def _format_fraction_ticks(values: list[float]) -> list[str]:
    return [f"{v:.2f}" for v in values]


def _annotate_points(ax: plt.Axes, x: list[float], y: list[float], as_percent: bool = True) -> None:
    span = max(y) - min(y) if len(y) > 1 else max(y[0], 1e-6)
    offset = max(0.01, 0.06 * max(span, 0.02))
    for xi, yi in zip(x, y):
        text = f"{yi * 100:.1f}%" if as_percent else f"{yi:.2f}"
        ax.annotate(
            text,
            xy=(xi, yi),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def _set_rate_ylim(ax: plt.Axes, values: list[float], min_span: float = 0.10) -> None:
    ymin = min(values)
    ymax = max(values)
    span = max(ymax - ymin, min_span)
    lower = max(0.0, ymin - 0.20 * span)
    upper = min(1.02, ymax + 0.25 * span)
    if upper - lower < min_span:
        upper = min(1.02, lower + min_span)
    ax.set_ylim(lower, upper)


def _style_axis(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", linestyle="--", alpha=0.30)
    ax.set_axisbelow(True)


def _plot_standard_metric(
    ax: plt.Axes,
    x: list[float],
    y: list[float],
    x_label: str,
    y_label: str,
    title: str,
    xticklabels: list[str] | None = None,
) -> None:
    ax.plot(x, y, marker="o", linewidth=2.0, markersize=6)
    _annotate_points(ax, x, y, as_percent=True)
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xticks(x)
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels)
    _set_rate_ylim(ax, y)
    _style_axis(ax)


def _plot_missing_metric(
    ax: plt.Axes,
    x: list[float],
    y: list[float],
    x_label: str,
    title: str,
    xticklabels: list[str] | None = None,
) -> None:
    # Plot missing-group rate in percentage units to make small differences visible.
    y_pct = [v * 100 for v in y]
    ax.plot(x, y_pct, marker="o", linewidth=2.0, markersize=6)
    for xi, yi in zip(x, y_pct):
        ax.annotate(
            f"{yi:.3f}%",
            xy=(xi, yi),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Rate (%)")
    ax.set_xticks(x)
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels)

    ymax = max(y_pct) if y_pct else 0.0
    ax.set_ylim(0.0, max(0.05, ymax * 1.35))
    _style_axis(ax)


def _plot_metric_grid(
    subset: pd.DataFrame,
    x_col: str,
    x_label: str,
    title: str,
    xticklabels: list[str] | None = None,
) -> plt.Figure:
    x = subset[x_col].tolist()

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6))
    axes = axes.ravel()

    metric_specs = [
        ("capture_rate", "Capture rate"),
        ("exact_match_rate", "Exact match rate"),
        ("within_tolerance_rate", "Within-5% agreement"),
        ("missing_group_rate", "Missing group rate"),
    ]

    for ax, (metric, metric_title) in zip(axes, metric_specs):
        y = subset[metric].tolist()
        if metric == "missing_group_rate":
            _plot_missing_metric(
                ax=ax,
                x=x,
                y=y,
                x_label=x_label,
                title=metric_title,
                xticklabels=xticklabels,
            )
        else:
            _plot_standard_metric(
                ax=ax,
                x=x,
                y=y,
                x_label=x_label,
                y_label="Rate",
                title=metric_title,
                xticklabels=xticklabels,
            )

    fig.suptitle(title, fontsize=15, fontweight="bold", x=0.5, y=0.98, ha="center")
    fig.subplots_adjust(top=0.87, hspace=0.40, wspace=0.26)
    return fig


def fig6_late_fraction_sensitivity(results_dir: str | Path, figures_dir: str | Path) -> None:
    summary = load_summary(results_dir)
    subset = summary[summary["group"] == "late_fraction"].copy()
    subset = subset.sort_values("requested_late_fraction")

    xticklabels = _format_fraction_ticks(subset["requested_late_fraction"].tolist())
    fig = _plot_metric_grid(
        subset=subset,
        x_col="requested_late_fraction",
        x_label="Late-event fraction",
        title="Late-fraction sensitivity (max delay fixed at 180 minutes)",
        xticklabels=xticklabels,
    )
    save(fig, Path(figures_dir) / "fig6_late_fraction_sensitivity.pdf")


def fig7_delay_severity_sensitivity(results_dir: str | Path, figures_dir: str | Path) -> None:
    summary = load_summary(results_dir)
    subset = summary[summary["group"] == "delay_severity"].copy()
    subset = subset.sort_values("requested_max_delay_minutes")

    xticklabels = [str(int(v)) for v in subset["requested_max_delay_minutes"].tolist()]
    fig = _plot_metric_grid(
        subset=subset,
        x_col="requested_max_delay_minutes",
        x_label="Maximum delay (minutes)",
        title="Delay-severity sensitivity (late fraction fixed at 15%)",
        xticklabels=xticklabels,
    )
    save(fig, Path(figures_dir) / "fig7_delay_severity_sensitivity.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate sensitivity figures")
    parser.add_argument("--results", default=str(RESULTS_DIR))
    parser.add_argument("--figures", default=str(FIGURES_DIR))
    args = parser.parse_args()

    figures_dir = to_abs(args.figures)
    Path(figures_dir).mkdir(parents=True, exist_ok=True)

    fig6_late_fraction_sensitivity(args.results, figures_dir)
    fig7_delay_severity_sensitivity(args.results, figures_dir)
    print("Sensitivity figures generated.")
