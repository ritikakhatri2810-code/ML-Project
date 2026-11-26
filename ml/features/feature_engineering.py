"""Leakage-free temporal and spatial feature engineering for RainCast AI."""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from ml.data_collection.collect_weather import OUTPUT_COLUMNS

RAIN_THRESHOLD_MM = 0.1

DEFAULT_TRAIN_START = "2010-01-01"
DEFAULT_TRAIN_END = "2019-12-31"
DEFAULT_VAL_START = "2020-01-01"
DEFAULT_VAL_END = "2021-12-31"
DEFAULT_TEST_START = "2022-01-01"
DEFAULT_TEST_END = "2025-12-31"

FORBIDDEN_FEATURE_NAMES: frozenset[str] = frozenset(
    {
        "city",
        "date",
        "target_date",
        "rain_tomorrow",
        "target_precip_mm",
        "next_day_rain",
        "next_day_precipitation_sum",
    }
)

PRECIP_LAGS: tuple[int, ...] = (1, 2, 3, 7, 14)
METRIC_LAG_SOURCES: dict[str, str] = {
    "temp_mean": "temperature_2m_mean",
    "humidity": "relative_humidity_2m_mean",
    "dew_point": "dew_point_2m_mean",
    "pressure": "pressure_msl_mean",
    "cloud_cover": "cloud_cover_mean",
    "wind_speed": "wind_speed_10m_mean",
}
METRIC_LAGS: tuple[int, ...] = (1, 3, 7)
ROLLING_WINDOWS: tuple[int, ...] = (3, 7, 14)

BASE_OBSERVED_FEATURES: tuple[str, ...] = (
    "latitude",
    "longitude",
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
    "cloud_cover_mean",
    "wind_speed_10m_max",
    "wind_speed_10m_mean",
    "wind_direction_10m_dominant",
    "pressure_msl_mean",
    "weather_code",
)


def get_feature_columns() -> list[str]:
    """Return the exact ordered feature column list used by XGBoost models."""
    cols: list[str] = list(BASE_OBSERVED_FEATURES)
    cols.extend(
        [
            "temp_range",
            "dew_point_spread",
            "wind_dir_sin",
            "wind_dir_cos",
            "pressure_diff_1d",
        ]
    )
    for lag in PRECIP_LAGS:
        cols.append(f"precip_lag_{lag}")

    for prefix in METRIC_LAG_SOURCES:
        for lag in METRIC_LAGS:
            cols.append(f"{prefix}_lag_{lag}")

    for win in ROLLING_WINDOWS:
        cols.extend(
            [
                f"precip_roll_sum_{win}",
                f"precip_roll_mean_{win}",
                f"precip_roll_std_{win}",
                f"precip_roll_max_{win}",
                f"temp_mean_roll_mean_{win}",
                f"humidity_roll_mean_{win}",
            ]
        )

    cols.extend(
        [
            "target_month",
            "target_day_of_year",
            "target_month_sin",
            "target_month_cos",
            "target_doy_sin",
            "target_doy_cos",
            "city_code",
        ]
    )
    return cols


def verify_no_leakage(feature_columns: Sequence[str]) -> None:
    """Assert no target, date, or raw city string columns enter the feature matrix."""
    bad = [
        col
        for col in feature_columns
        if col in FORBIDDEN_FEATURE_NAMES
        or col.startswith("target_precip")
        or col.startswith("next_day_")
    ]
    if bad:
        raise ValueError(f"Data leakage detected in feature columns: {bad}")
    if len(set(feature_columns)) != len(feature_columns):
        raise ValueError("Duplicate column names found in feature_columns.")


def assign_chronological_split(
    target_dates: pd.Series,
    train_start: str = DEFAULT_TRAIN_START,
    train_end: str = DEFAULT_TRAIN_END,
    val_start: str = DEFAULT_VAL_START,
    val_end: str = DEFAULT_VAL_END,
    test_start: str = DEFAULT_TEST_START,
    test_end: str = DEFAULT_TEST_END,
) -> pd.Series:
    """Assign each sample strictly to train, validation, or test by target_date."""
    dt_strs = target_dates.astype(str)
    split = pd.Series("ignore", index=target_dates.index, dtype="object")
    split[(dt_strs >= train_start) & (dt_strs <= train_end)] = "train"
    split[(dt_strs >= val_start) & (dt_strs <= val_end)] = "validation"
    split[(dt_strs >= test_start) & (dt_strs <= test_end)] = "test"
    return split


def _compute_causal_feature_columns(
    df: pd.DataFrame,
    target_dates: pd.Series,
) -> pd.DataFrame:
    """Compute strictly causal weather, lag, rolling, and target-calendar features."""
    working = df.copy()
    working["weather_code"] = pd.to_numeric(working["weather_code"], errors="coerce").astype("float32")
    working["temp_range"] = (working["temperature_2m_max"] - working["temperature_2m_min"]).astype("float32")
    working["dew_point_spread"] = (
        working["temperature_2m_mean"] - working["dew_point_2m_mean"]
    ).astype("float32")

    wind_rad = np.deg2rad(pd.to_numeric(working["wind_direction_10m_dominant"], errors="coerce"))
    working["wind_dir_sin"] = np.sin(wind_rad).astype("float32")
    working["wind_dir_cos"] = np.cos(wind_rad).astype("float32")

    # Causal precipitation lags relative to day t (and precipitation_sum itself is t+1's 1-day lag).
    precip = pd.to_numeric(working["precipitation_sum"], errors="coerce").astype("float32")
    for lag in PRECIP_LAGS:
        working[f"precip_lag_{lag}"] = precip.shift(lag).astype("float32")

    # Causal lags for temperature, humidity, dew point, pressure, cloud cover, wind speed.
    for prefix, src_col in METRIC_LAG_SOURCES.items():
        series = pd.to_numeric(working[src_col], errors="coerce").astype("float32")
        for lag in METRIC_LAGS:
            working[f"{prefix}_lag_{lag}"] = series.shift(lag).astype("float32")

    working["pressure_diff_1d"] = (
        pd.to_numeric(working["pressure_msl_mean"], errors="coerce").astype("float32")
        - working["pressure_lag_1"]
    ).astype("float32")

    # Strictly backward rolling statistics (center=False).
    temp_mean = pd.to_numeric(working["temperature_2m_mean"], errors="coerce").astype("float32")
    humidity = pd.to_numeric(working["relative_humidity_2m_mean"], errors="coerce").astype("float32")
    for win in ROLLING_WINDOWS:
        precip_roll = precip.rolling(window=win, min_periods=1)
        working[f"precip_roll_sum_{win}"] = precip_roll.sum().astype("float32")
        working[f"precip_roll_mean_{win}"] = precip_roll.mean().astype("float32")
        working[f"precip_roll_std_{win}"] = precip_roll.std(ddof=0).astype("float32")
        working[f"precip_roll_max_{win}"] = precip_roll.max().astype("float32")
        working[f"temp_mean_roll_mean_{win}"] = (
            temp_mean.rolling(window=win, min_periods=1).mean().astype("float32")
        )
        working[f"humidity_roll_mean_{win}"] = (
            humidity.rolling(window=win, min_periods=1).mean().astype("float32")
        )

    # Deterministic calendar features for target_date (t+1).
    target_dt = pd.to_datetime(target_dates, format="%Y-%m-%d", errors="coerce")
    working["target_month"] = target_dt.dt.month.astype("float32")
    working["target_day_of_year"] = target_dt.dt.day_of_year.astype("float32")
    working["target_month_sin"] = np.sin(
        2.0 * math.pi * working["target_month"] / 12.0
    ).astype("float32")
    working["target_month_cos"] = np.cos(
        2.0 * math.pi * working["target_month"] / 12.0
    ).astype("float32")
    working["target_doy_sin"] = np.sin(
        2.0 * math.pi * working["target_day_of_year"] / 365.25
    ).astype("float32")
    working["target_doy_cos"] = np.cos(
        2.0 * math.pi * working["target_day_of_year"] / 365.25
    ).astype("float32")

    working["city_code"] = np.float32(-1.0)
    working["target_date"] = target_dates

    for col in BASE_OBSERVED_FEATURES:
        if col not in ("latitude", "longitude"):
            working[col] = pd.to_numeric(working[col], errors="coerce").astype("float32")
    working["latitude"] = pd.to_numeric(working["latitude"], errors="coerce").astype("float32")
    working["longitude"] = pd.to_numeric(working["longitude"], errors="coerce").astype("float32")
    return working


def engineer_city_features(
    city_df: pd.DataFrame,
    rain_threshold_mm: float = RAIN_THRESHOLD_MM,
) -> pd.DataFrame:
    """Generate strictly causal features and t+1 targets for one city DataFrame.

    Every feature on row t uses observations strictly <= t (plus deterministic
    calendar coordinates of target_date = t+1). Targets come from shift(-1).
    """
    if city_df.empty:
        return pd.DataFrame()

    unique_cities = city_df["city"].astype(str).unique()
    if len(unique_cities) != 1:
        raise ValueError(
            f"engineer_city_features expects a single city per call, got {list(unique_cities)}."
        )

    df = city_df.reindex(columns=list(OUTPUT_COLUMNS)).copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)

    # Next-day prediction targets via strict single-city shift(-1).
    target_date = df["date"].shift(-1)
    target_precip = pd.to_numeric(df["precipitation_sum"], errors="coerce").shift(-1)

    df = _compute_causal_feature_columns(df, target_dates=target_date)
    df["target_precip_mm"] = target_precip.astype("float32")

    # Drop rows without valid t+1 target (e.g., final day of series).
    df = df[df["target_date"].notna() & df["target_precip_mm"].notna()].copy()
    df["rain_tomorrow"] = (df["target_precip_mm"] > rain_threshold_mm).astype("int8")

    return df.reset_index(drop=True)


def engineer_live_next_day_features(city_df: pd.DataFrame) -> pd.DataFrame:
    """Generate the exact 69 causal features for the latest as-of day to predict t+1.

    Requires at least 15 consecutive daily observations ending on as_of_date so
    all 14-day lags and rolling windows are populated without missingness.
    """
    if city_df.empty:
        raise ValueError("Recent observation dataset is empty.")

    unique_cities = city_df["city"].astype(str).unique()
    if len(unique_cities) != 1:
        raise ValueError(
            f"engineer_live_next_day_features expects a single city, got {list(unique_cities)}."
        )

    df = city_df.reindex(columns=list(OUTPUT_COLUMNS)).copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date", kind="mergesort").reset_index(drop=True)

    if len(df) < 15:
        raise ValueError(
            f"At least 15 consecutive daily observations are required for 14-day lags; got {len(df)}."
        )

    # Verify the final 15 dates are strictly consecutive with zero gaps.
    tail_dates = pd.to_datetime(df["date"].iloc[-15:], format="%Y-%m-%d")
    if not (tail_dates.diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("Recent observation window contains missing calendar dates.")

    target_dates = (
        pd.to_datetime(df["date"], format="%Y-%m-%d") + pd.Timedelta(days=1)
    ).dt.strftime("%Y-%m-%d")

    engineered = _compute_causal_feature_columns(df, target_dates=target_dates)
    return engineered.iloc[[-1]].reset_index(drop=True)


def fit_transform_city_encoding(
    train_cities: pd.Series,
    val_cities: pd.Series,
    test_cities: pd.Series,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Fit city OrdinalEncoder strictly on training data and transform all splits."""
    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1,
        dtype=np.float32,
    )
    train_encoded = encoder.fit_transform(train_cities.astype(str).to_frame()).ravel()
    val_encoded = (
        encoder.transform(val_cities.astype(str).to_frame()).ravel()
        if len(val_cities) > 0
        else np.empty(0, dtype=np.float32)
    )
    test_encoded = (
        encoder.transform(test_cities.astype(str).to_frame()).ravel()
        if len(test_cities) > 0
        else np.empty(0, dtype=np.float32)
    )
    mapping = {
        str(city_name): int(idx)
        for idx, city_name in enumerate(encoder.categories_[0])
    }
    return train_encoded, val_encoded, test_encoded, mapping


def build_feature_matrix_from_city_files(
    city_files: Iterable[Path],
    train_start: str = DEFAULT_TRAIN_START,
    train_end: str = DEFAULT_TRAIN_END,
    val_start: str = DEFAULT_VAL_START,
    val_end: str = DEFAULT_VAL_END,
    test_start: str = DEFAULT_TEST_START,
    test_end: str = DEFAULT_TEST_END,
    rain_threshold_mm: float = RAIN_THRESHOLD_MM,
) -> dict[str, dict[str, object]]:
    """Stream Parquet files one city at a time into chronological train/val/test splits."""
    feature_cols = get_feature_columns()
    verify_no_leakage(feature_cols)

    split_buckets: dict[str, list[pd.DataFrame]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    keep_cols = ["city", "date", "target_date", "rain_tomorrow", "target_precip_mm", *feature_cols]

    for file_path in city_files:
        city_df = pd.read_parquet(file_path, columns=list(OUTPUT_COLUMNS))
        engineered = engineer_city_features(city_df, rain_threshold_mm=rain_threshold_mm)
        del city_df

        if engineered.empty:
            continue

        splits = assign_chronological_split(
            engineered["target_date"],
            train_start=train_start,
            train_end=train_end,
            val_start=val_start,
            val_end=val_end,
            test_start=test_start,
            test_end=test_end,
        )
        for split_name in ("train", "validation", "test"):
            part = engineered.loc[splits == split_name, keep_cols]
            if not part.empty:
                split_buckets[split_name].append(part)

        del engineered, splits
        gc.collect()

    train_df = (
        pd.concat(split_buckets["train"], ignore_index=True)
        if split_buckets["train"]
        else pd.DataFrame(columns=keep_cols)
    )
    val_df = (
        pd.concat(split_buckets["validation"], ignore_index=True)
        if split_buckets["validation"]
        else pd.DataFrame(columns=keep_cols)
    )
    test_df = (
        pd.concat(split_buckets["test"], ignore_index=True)
        if split_buckets["test"]
        else pd.DataFrame(columns=keep_cols)
    )
    split_buckets.clear()
    gc.collect()

    if train_df.empty:
        raise ValueError("Training split is empty; cannot fit preprocessing or models.")

    tr_codes, val_codes, te_codes, city_mapping = fit_transform_city_encoding(
        train_df["city"],
        val_df["city"],
        test_df["city"],
    )
    train_df["city_code"] = tr_codes
    if not val_df.empty:
        val_df["city_code"] = val_codes
    if not test_df.empty:
        test_df["city_code"] = te_codes

    def pack_split(frame: pd.DataFrame) -> dict[str, object]:
        X = frame[feature_cols].to_numpy(dtype=np.float32, copy=True)
        y_cls = frame["rain_tomorrow"].to_numpy(dtype=np.int8, copy=True)
        y_reg = frame["target_precip_mm"].to_numpy(dtype=np.float32, copy=True)
        meta = frame[["city", "date", "target_date", "precipitation_sum"]].copy()
        return {
            "X": X,
            "y_cls": y_cls,
            "y_reg": y_reg,
            "meta": meta,
        }

    result = {
        "train": pack_split(train_df),
        "validation": pack_split(val_df),
        "test": pack_split(test_df),
        "artifacts": {
            "feature_columns": feature_cols,
            "city_mapping": city_mapping,
        },
    }
    del train_df, val_df, test_df
    gc.collect()
    return result
