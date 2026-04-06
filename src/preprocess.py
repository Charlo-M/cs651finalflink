# download data and out-of-order
from __future__ import annotations

import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

import argparse
from calendar import monthrange

import numpy as np
import pandas as pd
import requests

from common import (
    DATA_DIR,
    ORDERED_DEFAULT,
    RAW_DEFAULT,
    REPLAY_DEFAULT,
    SCHEMA,
    ensure_dirs,
    to_abs,
    write_event_csv,
)

SOCRATA_URL = "https://data.cityofchicago.org/resource/ijzp-q8t2.csv"


def _month_start_end(year: int, month: int) -> tuple[str, str]:
    last_day = monthrange(year, month)[1]
    start = f"{year:04d}-{month:02d}-01T00:00:00"
    end = f"{year:04d}-{month:02d}-{last_day:02d}T23:59:59"
    return start, end


def _build_month_where_clause(start_ts: str, end_ts: str) -> str:
    return (
        "date IS NOT NULL AND "
        "district IS NOT NULL AND "
        "community_area IS NOT NULL AND "
        f"date >= '{start_ts}' AND "
        f"date <= '{end_ts}'"
    )


def download_full_year_by_month(
    year: int,
    output_path: str | Path = RAW_DEFAULT,
    per_month_limit: int = 100_000,
) -> Path:
    """
    Download one full calendar year by querying each month separately, then merge.

    This avoids the 'single LIMIT truncates the year' problem.
    """
    output_path = to_abs(output_path)
    ensure_dirs(output_path.parent)

    monthly_frames = []

    print(f"Downloading full year {year} month-by-month ...")
    for month in range(1, 13):
        start_ts, end_ts = _month_start_end(year, month)
        params = {
            "$limit": int(per_month_limit),
            "$where": _build_month_where_clause(start_ts, end_ts),
            "$order": "date ASC",
            "$select": "id,date,primary_type,district,community_area",
        }

        print(f"  Month {month:02d}: {start_ts} -> {end_ts}")
        response = requests.get(SOCRATA_URL, params=params, timeout=180)
        response.raise_for_status()

        df_month = pd.read_csv(pd.io.common.StringIO(response.text))
        print(f"    downloaded rows: {len(df_month):,}")

        if len(df_month) >= per_month_limit:
            raise ValueError(
                f"Month {month:02d} hit per_month_limit={per_month_limit}. "
                "Increase --per-month-limit to avoid truncation."
            )

        monthly_frames.append(df_month)

    raw_df = pd.concat(monthly_frames, ignore_index=True)
    raw_df.to_csv(output_path, index=False)

    print(f"Saved full-year raw download to {output_path}")
    print(f"Total downloaded rows: {len(raw_df):,}")
    return output_path


def clean_raw_data(raw_path: str | Path, start_year: int, end_year: int) -> pd.DataFrame:
    raw_path = to_abs(raw_path)
    print(f"Cleaning {raw_path} ...")
    df = pd.read_csv(raw_path, low_memory=False)
    print(f"Raw rows: {len(df):,}")

    if df.empty:
        raise ValueError("The downloaded raw file is empty.")

    df["event_time"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["event_time"]).copy()

    df = df[(df["event_time"].dt.year >= start_year) & (df["event_time"].dt.year <= end_year)].copy()
    print(f"Rows after year filter {start_year}-{end_year}: {len(df):,}")

    if df.empty:
        raise ValueError("No rows remain after year filtering.")

    df["district"] = df["district"].astype(str).str.zfill(2).str.strip()
    df["community_area"] = df["community_area"].astype(str).str.strip()
    df["primary_type"] = df["primary_type"].fillna("UNKNOWN").astype(str).str.strip()

    df = df.dropna(subset=["district", "community_area"])
    df = df[["event_time", "primary_type", "district", "community_area"]].reset_index(drop=True)
    return df


def simulate_arrival_order(
    df: pd.DataFrame,
    late_fraction: float = 0.15,
    max_delay_minutes: int = 180,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 <= late_fraction <= 1.0:
        raise ValueError("late_fraction must be between 0 and 1")
    if max_delay_minutes < 0:
        raise ValueError("max_delay_minutes must be non-negative")
    if df.empty:
        raise ValueError("Cannot simulate arrival order on an empty dataframe.")

    base = df.sort_values("event_time").reset_index(drop=True).copy()
    rng = np.random.default_rng(seed)

    is_late = rng.random(len(base)) < late_fraction
    delays = np.zeros(len(base), dtype=np.int64)
    if is_late.any() and max_delay_minutes > 0:
        delays[is_late] = rng.integers(1, max_delay_minutes + 1, size=is_late.sum())

    base["arrival_delay_minutes"] = delays
    base["arrival_time"] = base["event_time"] + pd.to_timedelta(base["arrival_delay_minutes"], unit="m")

    replay = base.sort_values(["arrival_time", "event_time", "district", "community_area"]).reset_index(drop=True)
    ordered = base.sort_values(["event_time", "district", "community_area"]).reset_index(drop=True)
    return ordered[SCHEMA].copy(), replay[SCHEMA + ["arrival_time", "arrival_delay_minutes"]].copy()


def preprocess(
    raw_path: str | Path = RAW_DEFAULT,
    ordered_output: str | Path = ORDERED_DEFAULT,
    replay_output: str | Path = REPLAY_DEFAULT,
    start_year: int = 2024,
    end_year: int = 2024,
    late_fraction: float = 0.15,
    max_delay_minutes: int = 180,
    seed: int = 42,
) -> tuple[Path, Path]:
    df = clean_raw_data(raw_path, start_year, end_year)
    ordered_df, replay_df = simulate_arrival_order(
        df,
        late_fraction=late_fraction,
        max_delay_minutes=max_delay_minutes,
        seed=seed,
    )

    ordered_path = write_event_csv(ordered_df, ordered_output)
    replay_path = write_event_csv(replay_df[SCHEMA], replay_output)

    replay_meta = replay_df[["event_time", "arrival_time", "arrival_delay_minutes"]].copy()
    meta_path = to_abs(DATA_DIR / "replay_metadata.csv")
    ensure_dirs(meta_path.parent)
    replay_meta.to_csv(meta_path, index=False)

    max_delay = int(replay_df["arrival_delay_minutes"].max()) if len(replay_df) else 0

    print(f"Ordered event-time file: {ordered_path}")
    print(f"Out-of-order replay file: {replay_path}")
    print(f"Replay metadata file: {meta_path}")
    print(f"Event time range: {ordered_df['event_time'].min()} -> {ordered_df['event_time'].max()}")
    print(
        "Simulated late events: "
        f"{(replay_df['arrival_delay_minutes'] > 0).mean():.1%} of rows, "
        f"max delay {max_delay} minutes"
    )
    return ordered_path, replay_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and preprocess Chicago crime data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--per-month-limit", type=int, default=100_000)
    parser.add_argument("--raw", default=str(RAW_DEFAULT))
    parser.add_argument("--ordered-output", default=str(ORDERED_DEFAULT))
    parser.add_argument("--replay-output", default=str(REPLAY_DEFAULT))
    parser.add_argument("--late-fraction", type=float, default=0.15)
    parser.add_argument("--max-delay-minutes", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_path = Path(args.raw)
    if args.download:
        download_full_year_by_month(
            year=args.year,
            output_path=raw_path,
            per_month_limit=args.per_month_limit,
        )

    preprocess(
        raw_path=raw_path,
        ordered_output=args.ordered_output,
        replay_output=args.replay_output,
        start_year=args.year,
        end_year=args.year,
        late_fraction=args.late_fraction,
        max_delay_minutes=args.max_delay_minutes,
        seed=args.seed,
    )