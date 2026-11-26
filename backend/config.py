"""Application configuration for the RainCast AI backend."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings pointing to saved ML models, evaluation reports, and Parquet data."""

    app_name: str = "RainCast AI API"
    app_version: str = "1.0.0"
    api_prefix: str = "/api"
    models_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv("RAINCAST_MODELS_DIR", str(PROJECT_ROOT / "ml" / "models"))
        )
    )
    reports_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "RAINCAST_REPORTS_DIR",
                str(PROJECT_ROOT / "reports" / "model_evaluation"),
            )
        )
    )
    parquet_dir: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "RAINCAST_PARQUET_DIR",
                str(PROJECT_ROOT / "data" / "raw" / "india_weather_2010_2025.parquet"),
            )
        )
    )
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            origin.strip()
            for origin in os.getenv(
                "RAINCAST_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
            ).split(",")
            if origin.strip()
        )
    )


def get_settings() -> Settings:
    """Return Settings resolved from current environment."""
    return Settings()
