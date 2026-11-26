"""Health check endpoint."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends

from backend.config import Settings, get_settings
from backend.schemas import HealthResponse
from backend.services.dataset_service import list_available_locations
from backend.services.model_service import ModelService, get_model_service

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    settings: Settings = Depends(get_settings),
    model_service: ModelService = Depends(get_model_service),
) -> HealthResponse:
    """Return API liveness, loaded XGBoost model status, and dataset availability."""
    _, available_count, trained_count = list_available_locations(settings=settings)
    clf_loaded = model_service.classifier is not None
    reg_loaded = model_service.regressor is not None
    all_loaded = model_service.models_loaded and clf_loaded and reg_loaded

    return HealthResponse(
        status="ok" if all_loaded else "degraded",
        service=settings.app_name,
        version=settings.app_version,
        models_loaded=all_loaded,
        classifier_loaded=clf_loaded,
        regressor_loaded=reg_loaded,
        feature_count=model_service.feature_count,
        decision_threshold=model_service.decision_threshold,
        available_cities_count=available_count,
        trained_cities_count=trained_count,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
