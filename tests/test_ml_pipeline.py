"""Unit and integration tests for feature engineering, validation, and XGBoost training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.data_collection.collect_weather import OUTPUT_COLUMNS
from ml.features.feature_engineering import (
    assign_chronological_split,
    build_feature_matrix_from_city_files,
    engineer_city_features,
    engineer_live_next_day_features,
    fit_transform_city_encoding,
    get_feature_columns,
    verify_no_leakage,
)
from ml.training.dataset_validation import (
    snapshot_parquet_files,
    validate_snapshot_dataset,
)
from ml.training.evaluate_models import main as evaluate_main
from ml.training.train_models import train_and_evaluate


def _make_synthetic_city_df(
    city: str,
    start_date: str,
    end_date: str,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a synthetic city weather DataFrame matching OUTPUT_COLUMNS schema."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(dates)
    doy = dates.day_of_year.to_numpy()
    monsoon = ((dates.month >= 6) & (dates.month <= 9)).astype(np.float32)

    humidity = np.clip(52.0 + 30.0 * monsoon + rng.normal(0, 8, n), 15.0, 99.0).astype(np.float32)
    cloud = np.clip(25.0 + 55.0 * monsoon + rng.normal(0, 15, n), 0.0, 100.0).astype(np.float32)
    pressure = (1014.0 - 8.0 * monsoon + rng.normal(0, 2.5, n)).astype(np.float32)
    precip_signal = 0.08 * (humidity - 65.0) + 0.05 * (cloud - 50.0) + rng.normal(0, 1.5, n)
    precip = np.where(precip_signal > 0.8, np.exp(np.clip(precip_signal * 0.6, 0, 3.2)), 0.0).astype(
        np.float32
    )
    temp_mean = (25.0 + 6.0 * np.sin(2 * np.pi * doy / 365.25) + rng.normal(0, 1.5, n)).astype(
        np.float32
    )

    df = pd.DataFrame(
        {
            "city": pd.Series([city] * n, dtype="string"),
            "date": pd.Series(dates.strftime("%Y-%m-%d"), dtype="string"),
            "latitude": np.full(n, 28.5, dtype="float64"),
            "longitude": np.full(n, 77.25, dtype="float64"),
            "temperature_2m_mean": temp_mean,
            "temperature_2m_max": (temp_mean + 5.0).astype("float32"),
            "temperature_2m_min": (temp_mean - 4.5).astype("float32"),
            "relative_humidity_2m_mean": humidity,
            "dew_point_2m_mean": (temp_mean - (100.0 - humidity) * 0.18).astype("float32"),
            "precipitation_sum": precip,
            "rain_sum": precip,
            "precipitation_hours": np.where(precip > 0.1, np.clip(precip * 0.4, 1.0, 24.0), 0.0).astype(
                "float32"
            ),
            "cloud_cover_mean": cloud,
            "wind_speed_10m_max": rng.uniform(6.0, 32.0, n).astype("float32"),
            "wind_speed_10m_mean": rng.uniform(3.0, 18.0, n).astype("float32"),
            "wind_direction_10m_dominant": rng.uniform(0.0, 360.0, n).astype("float32"),
            "pressure_msl_mean": pressure,
            "weather_code": pd.Series(np.where(precip > 0.1, 61, 3), dtype="Int16"),
        }
    )
    return df.reindex(columns=list(OUTPUT_COLUMNS))


def test_causal_features_have_zero_future_leakage() -> None:
    feature_cols = get_feature_columns()
    verify_no_leakage(feature_cols)

    df_orig = _make_synthetic_city_df("Delhi", "2024-01-01", "2024-03-15", seed=1)
    df_mutated = df_orig.copy()
    # Mutate days after index 30 (from 2024-02-01 onward) drastically.
    df_mutated.loc[31:, "precipitation_sum"] = 999.0
    df_mutated.loc[31:, "temperature_2m_mean"] = -20.0
    df_mutated.loc[31:, "relative_humidity_2m_mean"] = 100.0

    feat_orig = engineer_city_features(df_orig)
    feat_mut = engineer_city_features(df_mutated)

    # All input features on rows 0..30 MUST be identical regardless of future changes at row >= 31!
    pd.testing.assert_frame_equal(
        feat_orig.loc[:30, feature_cols],
        feat_mut.loc[:30, feature_cols],
    )

    # Target at row 29 must match day 30's precipitation_sum, and row 30 reflects day 31's mutation.
    assert feat_orig.loc[29, "target_date"] == "2024-01-31"
    assert np.isclose(
        feat_orig.loc[29, "target_precip_mm"],
        df_orig.loc[30, "precipitation_sum"],
    )
    assert np.isclose(feat_mut.loc[30, "target_precip_mm"], 999.0)
    assert feat_mut.loc[30, "rain_tomorrow"] == 1


def test_chronological_split_and_train_only_city_encoding(tmp_path: Path) -> None:
    df1 = _make_synthetic_city_df("Delhi", "2019-12-20", "2022-01-10", seed=2)
    df2 = _make_synthetic_city_df("Mumbai", "2020-01-01", "2022-01-10", seed=3)

    p1 = tmp_path / "Delhi.parquet"
    p2 = tmp_path / "Mumbai.parquet"
    df1.to_parquet(p1, index=False)
    df2.to_parquet(p2, index=False)

    # Verify split assignment uses target_date strictly.
    splits = assign_chronological_split(
        pd.Series(["2019-12-31", "2020-01-01", "2021-12-31", "2022-01-01"])
    )
    assert splits.tolist() == ["train", "validation", "validation", "test"]

    # Mumbai only starts in 2020 (not present in train 2010-2019) -> must encode as -1!
    tr_codes, val_codes, te_codes, mapping = fit_transform_city_encoding(
        pd.Series(["Delhi", "Delhi"]),
        pd.Series(["Delhi", "Mumbai"]),
        pd.Series(["Mumbai"]),
    )
    assert mapping == {"Delhi": 0}
    assert tr_codes.tolist() == [0.0, 0.0]
    assert val_codes.tolist() == [0.0, -1.0]
    assert te_codes.tolist() == [-1.0]

    matrix = build_feature_matrix_from_city_files([p1, p2])
    assert set(matrix["train"]["meta"]["target_date"].str[:4]) == {"2019"}
    assert set(matrix["validation"]["meta"]["target_date"].str[:4]).issubset({"2020", "2021"})
    assert set(matrix["test"]["meta"]["target_date"].str[:4]) == {"2022"}


def test_dataset_validation_skips_temp_and_corrupted_files(tmp_path: Path) -> None:
    pdir = tmp_path / "weather.parquet"
    pdir.mkdir()

    # Valid complete file (short range for fast test)
    df_valid = _make_synthetic_city_df("Delhi", "2019-01-01", "2023-12-31", seed=4)
    df_valid.to_parquet(pdir / "Delhi.parquet", index=False)

    # Incomplete file missing dates
    df_incomplete = _make_synthetic_city_df("Mumbai", "2020-01-01", "2022-12-31", seed=5)
    df_incomplete.to_parquet(pdir / "Mumbai.parquet", index=False)

    # Corrupted file & hidden temp file
    (pdir / "Kolkata.parquet").write_bytes(b"corrupt_bytes")
    (pdir / ".Chennai_abc.tmp.parquet").write_bytes(b"temp_in_progress")

    snap = snapshot_parquet_files(pdir)
    assert [p.name for p in snap] == ["Delhi.parquet", "Kolkata.parquet", "Mumbai.parquet"]

    report = validate_snapshot_dataset(
        parquet_dir=pdir,
        expected_start="2019-01-01",
        expected_end="2023-12-31",
    )
    assert report.valid_cities_count == 1
    assert report.valid_city_files == [str(pdir / "Delhi.parquet")]
    assert "Mumbai.parquet" in report.skipped_files
    assert "Kolkata.parquet" in report.skipped_files


def test_end_to_end_training_and_evaluation_pipeline(tmp_path: Path) -> None:
    pdir = tmp_path / "parquet"
    mdir = tmp_path / "models"
    rdir = tmp_path / "reports"
    pdir.mkdir()

    # Build 2 complete synthetic cities spanning 2010-01-01..2025-12-31? Use fast 2018-2023 window with custom splits
    # Actually let's test the real default 2010-2025 span for 1 city (5844 rows -> <1s to generate and train!).
    df_delhi = _make_synthetic_city_df("Delhi", "2010-01-01", "2025-12-31", seed=10)
    df_mumbai = _make_synthetic_city_df("Mumbai", "2010-01-01", "2025-12-31", seed=11)
    df_delhi.to_parquet(pdir / "Delhi.parquet", index=False)
    df_mumbai.to_parquet(pdir / "Mumbai.parquet", index=False)

    result = train_and_evaluate(
        parquet_dir=pdir,
        models_dir=mdir,
        reports_dir=rdir,
        n_estimators=25,
        max_depth=3,
        n_jobs=2,
    )

    assert result["validation"]["valid_cities_count"] == 2
    assert (mdir / "rain_classifier.json").exists()
    assert (mdir / "rainfall_regressor.json").exists()
    assert (mdir / "feature_schema.json").exists()
    assert (mdir / "training_config.json").exists()
    assert (mdir / "training_metadata.json").exists()

    assert (rdir / "classification_metrics.json").exists()
    assert (rdir / "regression_metrics.json").exists()
    assert (rdir / "confusion_matrix.png").exists()
    assert (rdir / "feature_importance.png").exists()
    assert (rdir / "actual_vs_predicted.png").exists()

    schema = json.loads((mdir / "feature_schema.json").read_text(encoding="utf-8"))
    verify_no_leakage(schema["feature_columns"])
    assert schema["city_encoding"] == {"Delhi": 0, "Mumbai": 1}

    # Verify standalone evaluate_models CLI reloads and runs cleanly
    exit_code = evaluate_main(["--models-dir", str(mdir), "--reports-dir", str(rdir)])
    assert exit_code == 0


def test_engineer_live_next_day_features_matches_training_pipeline() -> None:
    df = _make_synthetic_city_df("Delhi", "2026-11-01", "2026-11-26", seed=99)
    feat_cols = get_feature_columns()
    full_feat_df = engineer_city_features(df)

    live_row = engineer_live_next_day_features(df)
    assert len(live_row) == 1
    assert feat_cols == get_feature_columns()
    assert len(feat_cols) == 69

    # Because training engineer_city_features drops the last row (shift(-1) target is NaN),
    # truncating df by 1 day produces an as-of date = 2026-11-25 row in full_feat_df to compare against.
    df_until_25 = df.iloc[:-1].copy()
    live_25 = engineer_live_next_day_features(df_until_25)
    assert live_25.iloc[0]["date"] == "2026-11-25"
    assert live_25.iloc[0]["target_date"] == "2026-11-26"

    hist_row_25 = full_feat_df.loc[full_feat_df["date"] == "2026-11-25"].iloc[0]
    for col in feat_cols:
        assert np.isclose(
            float(live_25.iloc[0][col]),
            float(hist_row_25[col]),
            atol=1e-5,
            equal_nan=False,
        ), f"Mismatch in live feature {col}"

    # Fewer than 15 days must fail cleanly instead of fabricating lags
    with pytest.raises(ValueError, match="At least 15"):
        engineer_live_next_day_features(df.iloc[:10].copy())
