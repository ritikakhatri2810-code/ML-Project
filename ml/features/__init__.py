"""Feature engineering subpackage for RainCast AI."""

from ml.features.feature_engineering import (
    DEFAULT_TRAIN_END,
    DEFAULT_TRAIN_START,
    DEFAULT_VAL_END,
    DEFAULT_VAL_START,
    DEFAULT_TEST_END,
    DEFAULT_TEST_START,
    RAIN_THRESHOLD_MM,
    assign_chronological_split,
    build_feature_matrix_from_city_files,
    engineer_city_features,
    engineer_live_next_day_features,
    fit_transform_city_encoding,
    get_feature_columns,
    verify_no_leakage,
)

__all__ = [
    "DEFAULT_TRAIN_START",
    "DEFAULT_TRAIN_END",
    "DEFAULT_VAL_START",
    "DEFAULT_VAL_END",
    "DEFAULT_TEST_START",
    "DEFAULT_TEST_END",
    "RAIN_THRESHOLD_MM",
    "assign_chronological_split",
    "build_feature_matrix_from_city_files",
    "engineer_city_features",
    "engineer_live_next_day_features",
    "fit_transform_city_encoding",
    "get_feature_columns",
    "verify_no_leakage",
]
