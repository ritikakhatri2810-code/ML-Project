"""Historical rainfall prediction endpoint powered by trained XGBoost models."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from backend.schemas import HistoricalPredictionRequest, HistoricalPredictionResponse
from backend.services.model_service import (
    InsufficientHistoryError,
    ModelService,
    ModelUnavailableError,
    get_model_service,
)

router = APIRouter(tags=["predictions"])


@router.post("/predict/historical", response_model=HistoricalPredictionResponse)
def predict_historical_rainfall(
    payload: HistoricalPredictionRequest,
    model_service: ModelService = Depends(get_model_service),
) -> HistoricalPredictionResponse:
    """Predict next-day rainfall probability and amount for a city as of a historical date."""
    try:
        return model_service.predict_historical(payload)
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (InsufficientHistoryError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
