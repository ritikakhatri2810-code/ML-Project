"""Safe read-only Parquet dataset validation for RainCast AI training."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from ml.data_collection.collect_weather import OUTPUT_COLUMNS

DEFAULT_PARQUET_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "india_weather_2010_2025.parquet"
DEFAULT_EXPECTED_START = "2010-01-01"
DEFAULT_EXPECTED_END = "2025-12-31"
RAIN_THRESHOLD_MM = 0.1

TRAIN_END = "2019-12-31"
VAL_START = "2020-01-01"
VAL_END = "2021-12-31"
TEST_START = "2022-01-01"

logger = logging.getLogger("raincast.training.validation")


@dataclass(frozen=True, slots=True)
class CityValidationStats:
    """Validation metrics for a single city Parquet file."""

    city: str
    file_path: str
    rows: int
    min_date: str
    max_date: str
    expected_days: int
    missing_dates_count: int
    duplicate_records: int
    missing_values_total: int
    rainy_target_rows: int
    dry_target_rows: int
    is_valid: bool
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Aggregated read-only validation summary across a Parquet snapshot."""

    parquet_dir: str
    snapshot_files_count: int
    valid_cities_count: int
    skipped_files: dict[str, str]
    valid_city_files: list[str]
    total_valid_records: int
    total_target_samples: int
    total_missing_values: int
    missing_values_by_column: dict[str, int]
    total_duplicate_records: int
    target_class_distribution: dict[str, Any]
    split_counts: dict[str, int]
    per_city: list[CityValidationStats]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload


def snapshot_parquet_files(parquet_dir: Path) -> list[Path]:
    """Snapshot finalized non-temporary Parquet files in parquet_dir at start time."""
    if not parquet_dir.exists() or not parquet_dir.is_dir():
        raise FileNotFoundError(f"Parquet directory does not exist: {parquet_dir}")

    return sorted(
        p
        for p in parquet_dir.iterdir()
        if p.is_file()
        and p.suffix == ".parquet"
        and not p.name.startswith(".")
        and ".tmp" not in p.name
    )


def validate_city_parquet_file(
    file_path: Path,
    expected_start: str = DEFAULT_EXPECTED_START,
    expected_end: str = DEFAULT_EXPECTED_END,
) -> tuple[CityValidationStats, dict[str, int], dict[str, int]]:
    """Read and validate one city Parquet file without modifying it."""
    expected_city = file_path.stem
    expected_dates = set(
        pd.date_range(start=expected_start, end=expected_end, freq="D").strftime("%Y-%m-%d")
    )
    expected_days = len(expected_dates)
    empty_missing = {col: 0 for col in OUTPUT_COLUMNS}
    empty_splits = {"train": 0, "validation": 0, "test": 0, "other": 0}

    try:
        if file_path.stat().st_size == 0:
            raise ValueError("File is empty (0 bytes).")

        schema_names = set(pq.read_schema(file_path).names)
        missing_cols = [c for c in OUTPUT_COLUMNS if c not in schema_names]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        df = pd.read_parquet(file_path, columns=list(OUTPUT_COLUMNS))
        if df.empty:
            raise ValueError("Dataset contains 0 rows.")

        unique_cities = df["city"].astype(str).unique().tolist()
        if unique_cities != [expected_city]:
            raise ValueError(
                f"Expected city [{expected_city}], found {unique_cities}."
            )

        dates_series = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="raise")
        date_strs = dates_series.dt.strftime("%Y-%m-%d")
        dup_count = int(date_strs.duplicated().sum())

        actual_dates = set(date_strs)
        missing_dates_count = len(expected_dates - actual_dates)
        min_date = str(date_strs.min())
        max_date = str(date_strs.max())

        missing_by_col = {col: int(df[col].isna().sum()) for col in OUTPUT_COLUMNS}
        missing_total = sum(missing_by_col.values())

        # Sort temporarily to compute exact next-day target and split distribution.
        ordered = (
            pd.DataFrame({"date": date_strs, "precip": df["precipitation_sum"]})
            .sort_values("date", kind="mergesort")
            .reset_index(drop=True)
        )
        target_date = ordered["date"].shift(-1)
        target_precip = ordered["precip"].shift(-1)
        valid_target_mask = target_date.notna() & target_precip.notna()

        valid_targets = target_precip[valid_target_mask]
        valid_target_dates = target_date[valid_target_mask]

        rainy_rows = int((valid_targets > RAIN_THRESHOLD_MM).sum())
        dry_rows = int((valid_targets <= RAIN_THRESHOLD_MM).sum())

        train_n = int(((valid_target_dates >= expected_start) & (valid_target_dates <= TRAIN_END)).sum())
        val_n = int(((valid_target_dates >= VAL_START) & (valid_target_dates <= VAL_END)).sum())
        test_n = int(((valid_target_dates >= TEST_START) & (valid_target_dates <= expected_end)).sum())
        other_n = int(len(valid_target_dates) - (train_n + val_n + test_n))
        split_counts = {
            "train": train_n,
            "validation": val_n,
            "test": test_n,
            "other": other_n,
        }

        is_valid = dup_count == 0 and missing_dates_count == 0
        error_msg = None
        if dup_count > 0:
            error_msg = f"Contains {dup_count} duplicate date rows."
        elif missing_dates_count > 0:
            error_msg = f"Missing {missing_dates_count} date(s) in {expected_start}..{expected_end}."

        stats = CityValidationStats(
            city=expected_city,
            file_path=str(file_path),
            rows=int(len(df)),
            min_date=min_date,
            max_date=max_date,
            expected_days=expected_days,
            missing_dates_count=missing_dates_count,
            duplicate_records=dup_count,
            missing_values_total=missing_total,
            rainy_target_rows=rainy_rows,
            dry_target_rows=dry_rows,
            is_valid=is_valid,
            error=error_msg,
        )
        del df, ordered
        return stats, missing_by_col, split_counts

    except Exception as exc:
        stats = CityValidationStats(
            city=expected_city,
            file_path=str(file_path),
            rows=0,
            min_date="",
            max_date="",
            expected_days=expected_days,
            missing_dates_count=expected_days,
            duplicate_records=0,
            missing_values_total=0,
            rainy_target_rows=0,
            dry_target_rows=0,
            is_valid=False,
            error=str(exc),
        )
        return stats, empty_missing, empty_splits


def validate_snapshot_dataset(
    parquet_dir: str | Path = DEFAULT_PARQUET_DIR,
    expected_start: str = DEFAULT_EXPECTED_START,
    expected_end: str = DEFAULT_EXPECTED_END,
) -> ValidationReport:
    """Snapshot and validate all completed city Parquet files in parquet_dir."""
    resolved_dir = Path(parquet_dir)
    snapshot = snapshot_parquet_files(resolved_dir)

    valid_city_files: list[str] = []
    skipped_files: dict[str, str] = {}
    per_city: list[CityValidationStats] = []
    missing_by_col_total = {col: 0 for col in OUTPUT_COLUMNS}
    split_totals = {"train": 0, "validation": 0, "test": 0, "other": 0}

    total_valid_records = 0
    total_duplicates = 0
    total_rainy = 0
    total_dry = 0

    for path in snapshot:
        stats, col_missing, city_splits = validate_city_parquet_file(
            path,
            expected_start=expected_start,
            expected_end=expected_end,
        )
        per_city.append(stats)
        if stats.is_valid:
            valid_city_files.append(str(path))
            total_valid_records += stats.rows
            total_duplicates += stats.duplicate_records
            total_rainy += stats.rainy_target_rows
            total_dry += stats.dry_target_rows
            for col, count in col_missing.items():
                missing_by_col_total[col] += count
            for split_name, count in city_splits.items():
                split_totals[split_name] += count
        else:
            skipped_files[path.name] = stats.error or "Validation failed"

    total_targets = total_rainy + total_dry
    rain_pct = round((total_rainy / total_targets) * 100.0, 2) if total_targets else 0.0
    dry_pct = round((total_dry / total_targets) * 100.0, 2) if total_targets else 0.0

    return ValidationReport(
        parquet_dir=str(resolved_dir),
        snapshot_files_count=len(snapshot),
        valid_cities_count=len(valid_city_files),
        skipped_files=skipped_files,
        valid_city_files=valid_city_files,
        total_valid_records=total_valid_records,
        total_target_samples=total_targets,
        total_missing_values=sum(missing_by_col_total.values()),
        missing_values_by_column=missing_by_col_total,
        total_duplicate_records=total_duplicates,
        target_class_distribution={
            "rain_tomorrow_1": total_rainy,
            "rain_tomorrow_0": total_dry,
            "rain_pct": rain_pct,
            "no_rain_pct": dry_pct,
        },
        split_counts=split_totals,
        per_city=per_city,
    )


def format_validation_report(report: ValidationReport) -> str:
    """Format a readable validation summary string."""
    lines = [
        "=" * 72,
        "RAINCAST AI DATASET VALIDATION REPORT",
        "=" * 72,
        f"Parquet directory       : {report.parquet_dir}",
        f"Snapshot files found    : {report.snapshot_files_count}",
        f"Valid complete cities   : {report.valid_cities_count}",
        f"Skipped/incomplete files: {len(report.skipped_files)}",
        f"Total valid records     : {report.total_valid_records:,}",
        f"Target samples (t+1)    : {report.total_target_samples:,}",
        f"Total missing values    : {report.total_missing_values:,}",
        f"Duplicate records       : {report.total_duplicate_records}",
        (
            "Target class balance    : "
            f"Rain (1)={report.target_class_distribution['rain_tomorrow_1']:,} "
            f"({report.target_class_distribution['rain_pct']}%) | "
            f"No Rain (0)={report.target_class_distribution['rain_tomorrow_0']:,} "
            f"({report.target_class_distribution['no_rain_pct']}%)"
        ),
        (
            "Split counts (target dt): "
            f"Train(2010-2019)={report.split_counts['train']:,} | "
            f"Val(2020-2021)={report.split_counts['validation']:,} | "
            f"Test(2022-2025)={report.split_counts['test']:,}"
        ),
        "-" * 72,
        "Per-city coverage:",
    ]
    for c in report.per_city:
        status = "VALID" if c.is_valid else f"SKIP ({c.error})"
        lines.append(
            f"  - {c.city:<18} | rows={c.rows:>4}/{c.expected_days} | "
            f"{c.min_date or 'N/A'}..{c.max_date or 'N/A'} | "
            f"missing={c.missing_values_total} | dupes={c.duplicate_records} | {status}"
        )
    lines.append("=" * 72)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Validate RainCast AI Parquet dataset snapshot.")
    parser.add_argument("--parquet-dir", default=str(DEFAULT_PARQUET_DIR))
    parser.add_argument("--start-date", default=DEFAULT_EXPECTED_START)
    parser.add_argument("--end-date", default=DEFAULT_EXPECTED_END)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args(argv)

    report = validate_snapshot_dataset(
        parquet_dir=args.parquet_dir,
        expected_start=args.start_date,
        expected_end=args.end_date,
    )
    print(format_validation_report(report))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return 0 if report.valid_cities_count > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
