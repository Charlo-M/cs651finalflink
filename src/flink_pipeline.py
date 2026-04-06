#Apache Flink pipeline for crime hotspot aggregation.

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from common import ensure_dirs, to_abs


def build_watermark_expr(watermark_minutes: int) -> str:
    if watermark_minutes < 0:
        raise ValueError("watermark_minutes must be non-negative")
    if watermark_minutes == 0:
        return "event_time"

    hours, minutes = divmod(watermark_minutes, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"INTERVAL '{hours}' HOUR")
    if minutes:
        parts.append(f"INTERVAL '{minutes}' MINUTE")

    return "event_time - " + " - ".join(parts)


def run_pipeline(
    input_csv: str,
    output_dir: str,
    window_hours: int = 6,
    watermark_minutes: int = 30,
    spatial_col: str = "district",
    parallelism: int = 1,
) -> Path:
    """Execute the Flink SQL pipeline and write window counts to a filesystem sink."""
    if window_hours <= 0:
        raise ValueError("window_hours must be positive")
    if watermark_minutes < 0:
        raise ValueError("watermark_minutes must be non-negative")
    if spatial_col not in {"district", "community_area"}:
        raise ValueError("spatial_col must be 'district' or 'community_area'")
    if parallelism <= 0:
        raise ValueError("parallelism must be positive")

    try:
        from pyflink.table import EnvironmentSettings, StreamTableEnvironment
    except ImportError as exc:
        raise ImportError(
            "pyflink is required to run the pipeline. Install it in your environment first."
        ) from exc

    input_path = to_abs(input_csv)
    output_path = to_abs(output_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    if output_path.exists():
        shutil.rmtree(output_path)
    ensure_dirs(output_path)

    input_uri = input_path.resolve().as_uri()
    output_uri = output_path.resolve().as_uri()
    watermark_expr = build_watermark_expr(watermark_minutes)

    print("=" * 72)
    print(
        "Running Flink pipeline | "
        f"input={input_path.name} | window={window_hours}h | "
        f"watermark={watermark_minutes}m | spatial={spatial_col} | parallelism={parallelism}"
    )
    print("=" * 72)

    t_env = StreamTableEnvironment.create(
        environment_settings=EnvironmentSettings.in_streaming_mode()
    )
    t_env.get_config().set("parallelism.default", str(parallelism))
    t_env.get_config().set("table.exec.source.idle-timeout", "1000ms")

    t_env.execute_sql(
        f"""
        CREATE TABLE crime_source (
            event_time     TIMESTAMP(3),
            primary_type   STRING,
            district       STRING,
            community_area STRING,
            WATERMARK FOR event_time AS {watermark_expr}
        ) WITH (
            'connector' = 'filesystem',
            'path' = '{input_uri}',
            'format' = 'csv',
            'csv.ignore-parse-errors' = 'true'
        )
        """
    )

    t_env.execute_sql(
        f"""
        CREATE TABLE hotspot_sink (
            window_start   TIMESTAMP(3),
            window_end     TIMESTAMP(3),
            spatial_unit   STRING,
            incident_count BIGINT
        ) WITH (
            'connector' = 'filesystem',
            'path' = '{output_uri}',
            'format' = 'csv'
        )
        """
    )

    stmt = t_env.create_statement_set()
    stmt.add_insert_sql(
        f"""
        INSERT INTO hotspot_sink
        SELECT
            window_start,
            window_end,
            {spatial_col} AS spatial_unit,
            COUNT(*) AS incident_count
        FROM TABLE(
            TUMBLE(
                TABLE crime_source,
                DESCRIPTOR(event_time),
                INTERVAL '{window_hours}' HOUR
            )
        )
        WHERE {spatial_col} IS NOT NULL AND TRIM({spatial_col}) <> ''
        GROUP BY window_start, window_end, {spatial_col}
        """
    )

    result = stmt.execute()
    result.wait()
    print(f"Finished. Results written to {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Flink crime hotspot pipeline")
    parser.add_argument(
        "--input",
        required=True,
        help="No-header CSV with event_time, primary_type, district, community_area",
    )
    parser.add_argument("--output", required=True, help="Output directory for Flink sink files")
    parser.add_argument("--window-hours", type=int, default=6)
    parser.add_argument("--watermark-minutes", type=int, default=30)
    parser.add_argument(
        "--spatial-col", choices=["district", "community_area"], default="district"
    )
    parser.add_argument("--parallelism", type=int, default=1)
    args = parser.parse_args()

    run_pipeline(
        input_csv=args.input,
        output_dir=args.output,
        window_hours=args.window_hours,
        watermark_minutes=args.watermark_minutes,
        spatial_col=args.spatial_col,
        parallelism=args.parallelism,
    )
