"""CPU-friendly XGBoost training pipeline for RainCast AI."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import resource
import time
from typing import Any, Sequence

import numpy as np
from xgboost import XGBClassifier, XGBRegressor

from ml.features.feature_engineering import (
    DEFAULT_TEST_END,
    DEFAULT_TEST_START,
    DEFAULT_TRAIN_END,
    DEFAULT_TRAIN_START,
    DEFAULT_VAL_END,
    DEFAULT_VAL_START,
    RAIN_THRESHOLD_MM,
    build_feature_matrix_from_city_files,
)
from ml.training.dataset_validation import (
    DEFAULT_PARQUET_DIR,
    format_validation_report,
    validate_snapshot_dataset,
)
from ml.training.evaluate_models import (
    DEFAULT_MODELS_DIR,
    DEFAULT_REPORTS_DIR,
    evaluate_all,
    tune_threshold_on_validation,
)

logger = logging.getLogger("raincast.training.train")


def get_peak_memory_mb() -> float:
    """Return peak resident set size (MB) of the current Linux process."""
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(rss_kb) / 1024.0, 2)


def train_and_evaluate(
    parquet_dir: str | Path = DEFAULT_PARQUET_DIR,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    reports_dir: str | Path = DEFAULT_REPORTS_DIR,
    n_estimators: int = 300,
    max_depth: int = 5,
    learning_rate: float = 0.05,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    n_jobs: int = 2,
    early_stopping_rounds: int = 30,
    random_state: int = 42,
    train_start: str = DEFAULT_TRAIN_START,
    train_end: str = DEFAULT_TRAIN_END,
    val_start: str = DEFAULT_VAL_START,
    val_end: str = DEFAULT_VAL_END,
    test_start: str = DEFAULT_TEST_START,
    test_end: str = DEFAULT_TEST_END,
) -> dict[str, Any]:
    """Validate snapshot, engineer causal features, train XGBoost models, and evaluate."""
    started = time.monotonic()
    resolved_parquet = Path(parquet_dir)
    resolved_models = Path(models_dir)
    resolved_reports = Path(reports_dir)
    resolved_models.mkdir(parents=True, exist_ok=True)
    resolved_reports.mkdir(parents=True, exist_ok=True)

    logger.info("Snapshotting and validating Parquet files in %s...", resolved_parquet)
    validation = validate_snapshot_dataset(
        parquet_dir=resolved_parquet,
        expected_start=train_start,
        expected_end=test_end,
    )
    logger.info("\n%s", format_validation_report(validation))

    if validation.valid_cities_count == 0:
        raise RuntimeError("No valid complete city Parquet files found in snapshot.")

    valid_paths = [Path(p) for p in validation.valid_city_files]

    logger.info("Building causal feature matrix for %d validated cities...", len(valid_paths))
    splits_data = build_feature_matrix_from_city_files(
        city_files=valid_paths,
        train_start=train_start,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        test_start=test_start,
        test_end=test_end,
        rain_threshold_mm=RAIN_THRESHOLD_MM,
    )

    train_split = splits_data["train"]
    val_split = splits_data["validation"]
    test_split = splits_data["test"]
    artifacts = splits_data["artifacts"]
    feature_columns: list[str] = artifacts["feature_columns"]
    city_mapping: dict[str, int] = artifacts["city_mapping"]

    X_train, y_train_cls, y_train_reg = train_split["X"], train_split["y_cls"], train_split["y_reg"]
    X_val, y_val_cls, y_val_reg = val_split["X"], val_split["y_cls"], val_split["y_reg"]
    X_test = test_split["X"]

    if len(X_val) == 0 or len(X_test) == 0:
        raise RuntimeError(
            f"Empty validation ({len(X_val)}) or test ({len(X_test)}) split; cannot train/evaluate."
        )

    pos_train = int((y_train_cls == 1).sum())
    neg_train = int((y_train_cls == 0).sum())
    scale_pos_weight = round(float(neg_train / max(pos_train, 1)), 4)

    logger.info(
        "Split shapes -> train=%s, val=%s, test=%s | train rain=%.2f%% | scale_pos_weight=%.4f",
        X_train.shape,
        X_val.shape,
        X_test.shape,
        (pos_train / len(y_train_cls)) * 100.0,
        scale_pos_weight,
    )

    clf_params: dict[str, Any] = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "tree_method": "hist",
        "n_jobs": n_jobs,
        "eval_metric": "logloss",
        "scale_pos_weight": scale_pos_weight,
        "early_stopping_rounds": early_stopping_rounds,
        "random_state": random_state,
    }
    reg_params: dict[str, Any] = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "tree_method": "hist",
        "n_jobs": n_jobs,
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "early_stopping_rounds": early_stopping_rounds,
        "random_state": random_state,
    }

    t0 = time.monotonic()
    logger.info("Training XGBClassifier (rain_tomorrow)...")
    classifier = XGBClassifier(**clf_params)
    classifier.fit(
        X_train,
        y_train_cls,
        eval_set=[(X_val, y_val_cls)],
        verbose=False,
    )
    clf_time = round(time.monotonic() - t0, 2)

    val_probs = classifier.predict_proba(X_val)[:, 1]
    decision_threshold = tune_threshold_on_validation(y_val_cls, val_probs)
    logger.info(
        "Classifier trained in %.2fs (best_iteration=%s, val-tuned threshold=%.4f).",
        clf_time,
        getattr(classifier, "best_iteration", n_estimators),
        decision_threshold,
    )

    t1 = time.monotonic()
    logger.info("Training XGBRegressor (next-day precipitation_sum mm)...")
    regressor = XGBRegressor(**reg_params)
    regressor.fit(
        X_train,
        y_train_reg,
        eval_set=[(X_val, y_val_reg)],
        verbose=False,
    )
    reg_time = round(time.monotonic() - t1, 2)
    logger.info(
        "Regressor trained in %.2fs (best_iteration=%s).",
        reg_time,
        getattr(regressor, "best_iteration", n_estimators),
    )

    # Save model artifacts
    classifier.save_model(resolved_models / "rain_classifier.json")
    regressor.save_model(resolved_models / "rainfall_regressor.json")

    feature_schema = {
        "feature_columns": feature_columns,
        "feature_count": len(feature_columns),
        "dtype": "float32",
        "city_encoding": city_mapping,
        "classification_target": "rain_tomorrow (next_day precipitation_sum > 0.1)",
        "regression_target": "next_day precipitation_sum (mm)",
        "rain_threshold_mm": RAIN_THRESHOLD_MM,
    }
    (resolved_models / "feature_schema.json").write_text(
        json.dumps(feature_schema, indent=2),
        encoding="utf-8",
    )

    training_config = {
        "classifier_params": clf_params,
        "regressor_params": reg_params,
        "decision_threshold": decision_threshold,
        "rain_threshold_mm": RAIN_THRESHOLD_MM,
        "splits": {
            "train_start": train_start,
            "train_end": train_end,
            "val_start": val_start,
            "val_end": val_end,
            "test_start": test_start,
            "test_end": test_end,
        },
    }
    (resolved_models / "training_config.json").write_text(
        json.dumps(training_config, indent=2),
        encoding="utf-8",
    )

    cls_report, reg_report = evaluate_all(
        classifier=classifier,
        regressor=regressor,
        splits_data=splits_data,
        feature_columns=feature_columns,
        threshold=decision_threshold,
        reports_dir=resolved_reports,
    )

    total_time = round(time.monotonic() - started, 2)
    peak_mem_mb = get_peak_memory_mb()

    training_metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "parquet_dir": str(resolved_parquet),
        "valid_cities_count": validation.valid_cities_count,
        "valid_cities": sorted(city_mapping.keys()),
        "valid_city_files": validation.valid_city_files,
        "skipped_files": validation.skipped_files,
        "total_valid_records": validation.total_valid_records,
        "split_sample_counts": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "train_class_distribution": {
            "rain_1": pos_train,
            "no_rain_0": neg_train,
            "scale_pos_weight": scale_pos_weight,
        },
        "classifier_best_iteration": int(getattr(classifier, "best_iteration", n_estimators - 1)),
        "regressor_best_iteration": int(getattr(regressor, "best_iteration", n_estimators - 1)),
        "timings_seconds": {
            "classifier_fit": clf_time,
            "regressor_fit": reg_time,
            "total_pipeline": total_time,
        },
        "peak_memory_mb": peak_mem_mb,
    }
    (resolved_models / "training_metadata.json").write_text(
        json.dumps(training_metadata, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "Training & evaluation complete in %.2fs | Peak RSS memory: %.2f MB",
        total_time,
        peak_mem_mb,
    )
    return {
        "validation": validation.to_dict(),
        "training_metadata": training_metadata,
        "classification_report": cls_report,
        "regression_report": reg_report,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train RainCast AI XGBoost models.")
    parser.add_argument("--parquet-dir", default=str(DEFAULT_PARQUET_DIR))
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--n-jobs", type=int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = build_arg_parser().parse_args(argv)
    train_and_evaluate(
        parquet_dir=args.parquet_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        n_jobs=args.n_jobs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
