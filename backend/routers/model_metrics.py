"""Saved XGBoost model info, metrics, features, plots, and test predictions endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse

from backend.schemas import (
    ActualVsPredictedResponse,
    FeaturesSchemaResponse,
    ModelsMetricsResponse,
    ModelsOverviewResponse,
)
from backend.services.model_service import (
    ModelService,
    ModelUnavailableError,
    get_model_service,
)

router = APIRouter(tags=["models"])


@router.get("/models", response_model=ModelsOverviewResponse)
def get_models_overview(
    model_service: ModelService = Depends(get_model_service),
) -> ModelsOverviewResponse:
    """Return loaded model types, metadata, feature count, threshold, and training period."""
    try:
        return model_service.get_models_overview()
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/models/features", response_model=FeaturesSchemaResponse)
def get_models_features(
    model_service: ModelService = Depends(get_model_service),
) -> FeaturesSchemaResponse:
    """Return the exact 69-feature schema, descriptions, and importances."""
    try:
        return model_service.get_features_schema()
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/models/metrics", response_model=ModelsMetricsResponse)
def get_models_metrics(
    model_service: ModelService = Depends(get_model_service),
) -> ModelsMetricsResponse:
    """Return real saved classification, regression, metadata, and feature importance reports."""
    try:
        return model_service.get_models_metrics()
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/models/actual-vs-predicted", response_model=ActualVsPredictedResponse)
def get_actual_vs_predicted(
    max_samples: int = Query(default=600, ge=50, le=2000),
    model_service: ModelService = Depends(get_model_service),
) -> ActualVsPredictedResponse:
    """Return real sampled held-out test set predictions from the saved XGBoostRegressor."""
    try:
        return model_service.get_actual_vs_predicted_samples(max_samples=max_samples)
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/models/plots/{plot_name}")
def get_evaluation_plot(
    plot_name: str,
    model_service: ModelService = Depends(get_model_service),
) -> FileResponse:
    """Serve a saved PNG evaluation chart from reports/model_evaluation/."""
    try:
        plot_path = model_service.get_plot_path(plot_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(plot_path, media_type="image/png")
