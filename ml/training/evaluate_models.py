"""Evaluation metrics, baseline comparisons, and diagnostic plots for RainCast AI."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "ml" / "models"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports" / "model_evaluation"

logger = logging.getLogger("raincast.training.evaluate")


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute comprehensive binary classification metrics."""
    y_true_int = np.asarray(y_true, dtype=np.int8)
    probs = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (probs >= threshold).astype(np.int8)

    pos_count = int((y_true_int == 1).sum())
    neg_count = int((y_true_int == 0).sum())
    total = len(y_true_int)

    has_both_classes = pos_count > 0 and neg_count > 0
    roc_auc = float(roc_auc_score(y_true_int, probs)) if has_both_classes else None
    pr_auc = float(average_precision_score(y_true_int, probs)) if pos_count > 0 else None
    cm = confusion_matrix(y_true_int, y_pred, labels=[0, 1]).tolist()

    return {
        "threshold": round(float(threshold), 4),
        "samples": int(total),
        "class_distribution": {
            "rain_1": pos_count,
            "no_rain_0": neg_count,
            "rain_rate_pct": round((pos_count / total) * 100.0, 2) if total else 0.0,
        },
        "accuracy": round(float(accuracy_score(y_true_int, y_pred)), 4),
        "precision": round(float(precision_score(y_true_int, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_int, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_int, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "brier_score": round(float(brier_score_loss(y_true_int, probs)), 4),
        "confusion_matrix": {
            "labels": ["No Rain (0)", "Rain (1)"],
            "matrix": cm,
            "tn": int(cm[0][0]),
            "fp": int(cm[0][1]),
            "fn": int(cm[1][0]),
            "tp": int(cm[1][1]),
        },
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rain_threshold_mm: float = RAIN_THRESHOLD_MM,
) -> dict[str, Any]:
    """Compute rainfall regression metrics overall and on rainy days."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    y_p_clipped = np.clip(y_p, 0.0, None)

    rainy_mask = y_t > rain_threshold_mm
    rainy_count = int(rainy_mask.sum())

    rainy_mae = (
        float(mean_absolute_error(y_t[rainy_mask], y_p_clipped[rainy_mask]))
        if rainy_count > 0
        else None
    )
    raw_rainy_mae = (
        float(mean_absolute_error(y_t[rainy_mask], y_p[rainy_mask]))
        if rainy_count > 0
        else None
    )

    return {
        "samples": int(len(y_t)),
        "rainy_day_samples": rainy_count,
        "mae_mm": round(float(mean_absolute_error(y_t, y_p_clipped)), 4),
        "rmse_mm": round(float(root_mean_squared_error(y_t, y_p_clipped)), 4),
        "r2_score": round(float(r2_score(y_t, y_p_clipped)), 4) if len(y_t) > 1 else None,
        "rainy_day_mae_mm": round(rainy_mae, 4) if rainy_mae is not None else None,
        "unclipped": {
            "mae_mm": round(float(mean_absolute_error(y_t, y_p)), 4),
            "rmse_mm": round(float(root_mean_squared_error(y_t, y_p)), 4),
            "r2_score": round(float(r2_score(y_t, y_p)), 4) if len(y_t) > 1 else None,
            "rainy_day_mae_mm": round(raw_rainy_mae, 4) if raw_rainy_mae is not None else None,
        },
    }


def tune_threshold_on_validation(
    y_val: np.ndarray,
    val_probs: np.ndarray,
) -> float:
    """Select F1-maximizing probability threshold strictly on the validation set."""
    best_threshold = 0.5
    best_f1 = -1.0
    for candidate in np.linspace(0.20, 0.80, 25):
        preds = (val_probs >= candidate).astype(np.int8)
        score = float(f1_score(y_val, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_threshold = float(candidate)
    return round(best_threshold, 4)


def plot_confusion_matrix(cm_matrix: list[list[int]], output_path: Path) -> None:
    """Save a formatted confusion matrix heatmap PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm_matrix, dtype=np.int64)

    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["No Rain (0)", "Rain (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("Actual Label", fontsize=11)
    ax.set_title("Test Set Confusion Matrix (Rain Tomorrow)", fontsize=12, fontweight="bold")

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(2):
        for j in range(2):
            color = "white" if arr[i, j] > thresh else "#0f172a"
            ax.text(
                j,
                i,
                f"{arr[i, j]:,}",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    feature_columns: Sequence[str],
    clf_importances: np.ndarray,
    reg_importances: np.ndarray,
    output_path: Path,
    top_n: int = 20,
) -> None:
    """Save top-N feature importance comparison plot for classifier and regressor."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = np.asarray(feature_columns)
    clf_imp = np.asarray(clf_importances, dtype=np.float64)
    reg_imp = np.asarray(reg_importances, dtype=np.float64)

    combined = 0.5 * (clf_imp + reg_imp)
    top_idx = np.argsort(combined)[-min(top_n, len(names)) :]

    y_pos = np.arange(len(top_idx))
    height = 0.38

    fig, ax = plt.subplots(figsize=(10, 7), dpi=150)
    ax.barh(y_pos + height / 2, clf_imp[top_idx], height=height, label="Classifier", color="#06b6d4")
    ax.barh(y_pos - height / 2, reg_imp[top_idx], height=height, label="Regressor", color="#3b82f6")
    ax.set_yticks(y_pos, labels=names[top_idx], fontsize=9)
    ax.set_xlabel("Gain / Importance Share", fontsize=10)
    ax.set_title(f"Top {len(top_idx)} XGBoost Feature Importances", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    max_points: int = 15000,
) -> None:
    """Save Actual vs Predicted daily rainfall scatter plot on test data."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)

    if len(y_t) > max_points:
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(y_t), size=max_points, replace=False)
        y_t_plot = y_t[sample_idx]
        y_p_plot = y_p[sample_idx]
    else:
        y_t_plot = y_t
        y_p_plot = y_p

    max_val = max(float(y_t_plot.max()), float(y_p_plot.max()), 10.0)

    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    ax.scatter(y_t_plot, y_p_plot, alpha=0.35, s=14, color="#0284c7", edgecolors="none")
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Ideal (y = x)")
    ax.set_xlim(0, max_val * 1.03)
    ax.set_ylim(0, max_val * 1.03)
    ax.set_xlabel("Actual Next-Day Rainfall (mm)", fontsize=11)
    ax.set_ylabel("Predicted Next-Day Rainfall (mm)", fontsize=11)
    ax.set_title("Test Set: Actual vs Predicted Rainfall", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_all(
    classifier: XGBClassifier,
    regressor: XGBRegressor,
    splits_data: dict[str, dict[str, Any]],
    feature_columns: Sequence[str],
    threshold: float,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run full classification, regression, baseline, and plot evaluation."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_split = splits_data["train"]
    val_split = splits_data["validation"]
    test_split = splits_data["test"]

    X_val, y_val_cls, y_val_reg = val_split["X"], val_split["y_cls"], val_split["y_reg"]
    X_test, y_test_cls, y_test_reg = test_split["X"], test_split["y_cls"], test_split["y_reg"]
    test_meta = test_split["meta"]

    # Model predictions
    val_probs = classifier.predict_proba(X_val)[:, 1]
    test_probs = classifier.predict_proba(X_test)[:, 1]
    val_reg_pred = regressor.predict(X_val)
    test_reg_pred = regressor.predict(X_test)

    # Baselines derived without any future leakage
    persist_prob = (test_meta["precipitation_sum"].to_numpy(dtype=np.float64) > RAIN_THRESHOLD_MM).astype(
        np.float64
    )
    train_rain_rate = float(np.mean(train_split["y_cls"]))
    majority_prob = np.full(len(y_test_cls), 1.0 if train_rain_rate >= 0.5 else 0.0, dtype=np.float64)

    persist_mm = np.nan_to_num(
        test_meta["precipitation_sum"].to_numpy(dtype=np.float64),
        nan=0.0,
    )
    train_mean_mm = float(np.mean(train_split["y_reg"]))
    mean_dummy_mm = np.full(len(y_test_reg), train_mean_mm, dtype=np.float64)

    test_cls_metrics = compute_classification_metrics(y_test_cls, test_probs, threshold=threshold)
    test_cls_default_05 = compute_classification_metrics(y_test_cls, test_probs, threshold=0.5)
    val_cls_metrics = compute_classification_metrics(y_val_cls, val_probs, threshold=threshold)

    classification_report = {
        "target": "rain_tomorrow (next_day precipitation_sum > 0.1 mm)",
        "decision_threshold": threshold,
        "test_metrics": test_cls_metrics,
        "test_metrics_at_0_5": test_cls_default_05,
        "validation_metrics": val_cls_metrics,
        "baselines_on_test": {
            "persistence_yesterday_rain": compute_classification_metrics(
                y_test_cls,
                persist_prob,
                threshold=0.5,
            ),
            "majority_class_dummy": compute_classification_metrics(
                y_test_cls,
                majority_prob,
                threshold=0.5,
            ),
        },
    }

    regression_report = {
        "target": "next_day precipitation_sum (mm)",
        "test_metrics": compute_regression_metrics(y_test_reg, test_reg_pred),
        "validation_metrics": compute_regression_metrics(y_val_reg, val_reg_pred),
        "baselines_on_test": {
            "persistence_yesterday_precip_mm": compute_regression_metrics(y_test_reg, persist_mm),
            "mean_train_precip_dummy": compute_regression_metrics(y_test_reg, mean_dummy_mm),
        },
    }

    (reports_dir / "classification_metrics.json").write_text(
        json.dumps(classification_report, indent=2),
        encoding="utf-8",
    )
    (reports_dir / "regression_metrics.json").write_text(
        json.dumps(regression_report, indent=2),
        encoding="utf-8",
    )

    plot_confusion_matrix(
        test_cls_metrics["confusion_matrix"]["matrix"],
        reports_dir / "confusion_matrix.png",
    )
    plot_feature_importance(
        feature_columns=feature_columns,
        clf_importances=classifier.feature_importances_,
        reg_importances=regressor.feature_importances_,
        output_path=reports_dir / "feature_importance.png",
    )
    plot_actual_vs_predicted(
        y_true=y_test_reg,
        y_pred=test_reg_pred,
        output_path=reports_dir / "actual_vs_predicted.png",
    )

    return classification_report, regression_report


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Evaluate saved RainCast AI XGBoost models.")
    parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    parser.add_argument("--reports-dir", default=str(DEFAULT_REPORTS_DIR))
    args = parser.parse_args(argv)

    models_dir = Path(args.models_dir)
    reports_dir = Path(args.reports_dir)

    feature_schema = json.loads((models_dir / "feature_schema.json").read_text(encoding="utf-8"))
    training_config = json.loads((models_dir / "training_config.json").read_text(encoding="utf-8"))
    training_meta = json.loads((models_dir / "training_metadata.json").read_text(encoding="utf-8"))

    classifier = XGBClassifier()
    classifier.load_model(models_dir / "rain_classifier.json")
    regressor = XGBRegressor()
    regressor.load_model(models_dir / "rainfall_regressor.json")

    city_files = [Path(p) for p in training_meta["valid_city_files"]]
    splits = training_config["splits"]
    data = build_feature_matrix_from_city_files(
        city_files=city_files,
        train_start=splits["train_start"],
        train_end=splits["train_end"],
        val_start=splits["val_start"],
        val_end=splits["val_end"],
        test_start=splits["test_start"],
        test_end=splits["test_end"],
        rain_threshold_mm=training_config["rain_threshold_mm"],
    )

    cls_rep, reg_rep = evaluate_all(
        classifier=classifier,
        regressor=regressor,
        splits_data=data,
        feature_columns=feature_schema["feature_columns"],
        threshold=float(training_config["decision_threshold"]),
        reports_dir=reports_dir,
    )
    logger.info("Test Classification: %s", cls_rep["test_metrics"])
    logger.info("Test Regression: %s", reg_rep["test_metrics"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
