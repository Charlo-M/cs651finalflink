# helpers

from __future__ import annotations

import csv
import glob
import json
import os
from pathlib import Path
from typing import Iterable

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
LOGS_DIR = PROJECT_ROOT / "logs"

RAW_DEFAULT = DATA_DIR / "crimes_raw.csv"
ORDERED_DEFAULT = DATA_DIR / "crimes_ordered.csv"
REPLAY_DEFAULT = DATA_DIR / "crimes_replay_ooo.csv"

SCHEMA = ["event_time", "primary_type", "district", "community_area"]
OUTPUT_SCHEMA = ["window_start", "window_end", "spatial_unit", "incident_count"]


def ensure_dirs(*paths: os.PathLike | str) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def to_abs(path: os.PathLike | str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def read_event_csv(path: os.PathLike | str) -> pd.DataFrame:
    """Read a no-header event CSV used by Flink and pandas reference code."""
    csv_path = to_abs(path)
    df = pd.read_csv(csv_path, header=None, names=SCHEMA)
    df["event_time"] = pd.to_datetime(df["event_time"], errors="coerce")
    df = df.dropna(subset=["event_time"]).copy()
    df["district"] = df["district"].astype(str).str.strip()
    df["community_area"] = df["community_area"].astype(str).str.strip()
    df["primary_type"] = df["primary_type"].astype(str).str.strip()
    return df.reset_index(drop=True)


def write_event_csv(df: pd.DataFrame, path: os.PathLike | str) -> Path:
    out_path = to_abs(path)
    ensure_dirs(out_path.parent)
    out = df.copy()
    out["event_time"] = pd.to_datetime(out["event_time"], errors="coerce")
    out = out.dropna(subset=["event_time"])
    out["event_time"] = out["event_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
    out[SCHEMA].to_csv(out_path, index=False, header=False, quoting=csv.QUOTE_MINIMAL)
    return out_path


def list_output_files(output_dir: os.PathLike | str) -> list[Path]:
    base = to_abs(output_dir)
    patterns = [
        str(base / "*.csv"),
        str(base / "**" / "*.csv"),
        str(base / "part-*"),
        str(base / "**" / "part-*"),
    ]
    files: list[Path] = []
    for pattern in patterns:
        files.extend(Path(p) for p in glob.glob(pattern, recursive=True))
    return sorted(set(files))


def load_flink_output(output_dir: os.PathLike | str) -> pd.DataFrame:
    files = list_output_files(output_dir)
    if not files:
        raise FileNotFoundError(
            f"No Flink output files found in {to_abs(output_dir)}. "
            "Run the pipeline first."
        )

    dfs = []
    for file_path in files:
        try:
            df = pd.read_csv(file_path, header=None, names=OUTPUT_SCHEMA)
            dfs.append(df)
        except Exception as exc:  # pragma: no cover - defensive logging
            print(f"Warning: could not read {file_path}: {exc}")

    if not dfs:
        raise ValueError(f"Found files in {to_abs(output_dir)} but none could be parsed.")

    result = pd.concat(dfs, ignore_index=True)
    result["window_start"] = pd.to_datetime(result["window_start"], errors="coerce")
    result["window_end"] = pd.to_datetime(result["window_end"], errors="coerce")
    result["incident_count"] = pd.to_numeric(result["incident_count"], errors="coerce")
    result = result.dropna(subset=["window_start", "window_end", "spatial_unit", "incident_count"])
    result["incident_count"] = result["incident_count"].astype(int)
    result["spatial_unit"] = result["spatial_unit"].astype(str)
    return result.sort_values(["window_start", "spatial_unit"]).reset_index(drop=True)


def save_json(obj: object, path: os.PathLike | str) -> Path:
    out_path = to_abs(path)
    ensure_dirs(out_path.parent)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    return out_path


def top_k_sets_by_window(df: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    rows = []
    for window_start, chunk in df.groupby("window_start"):
        top_units = (
            chunk.sort_values(["incident_count", "spatial_unit"], ascending=[False, True])
            .head(k)["spatial_unit"]
            .tolist()
        )
        rows.append({"window_start": window_start, "top_k": set(top_units)})
    return pd.DataFrame(rows).sort_values("window_start").reset_index(drop=True)


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    set_a = set(a)
    set_b = set(b)
    union = set_a | set_b
    if not union:
        return 1.0
    return len(set_a & set_b) / len(union)
