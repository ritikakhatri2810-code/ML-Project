"""Historical and live next-day rainfall prediction endpoints powered by XGBoost."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from backend.schemas import (
    HistoricalPredictionRequest,
    HistoricalPredictionResponse,
    LiveMLPredictionRequest,
    LiveMLPredictionResponse,
)
from backend.services.forecast_service import (
    ForecastProviderError,
    ForecastProviderTimeoutError,
    ForecastRateLimitError,
    ForecastService,
    ForecastValidationError,
    get_forecast_service,
)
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


@router.post("/predict/live", response_model=LiveMLPredictionResponse)
async def predict_live_next_day_rainfall(
    payload: LiveMLPredictionRequest,
    model_service: ModelService = Depends(get_model_service),
    forecast_service: ForecastService = Depends(get_forecast_service),
) -> LiveMLPredictionResponse:
    """Predict next-day rainfall using saved XGBoost models and latest Open-Meteo observations."""
    try:
        obs_df, fetched_at = await forecast_service.fetch_recent_observations_for_live_ml(
            payload.city
        )
        return model_service.predict_live_next_day(
            city_name=payload.city,
            recent_obs_df=obs_df,
            fetched_at_utc=fetched_at,
            requested_target_date=payload.target_date,
        )
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ForecastProviderTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except ForecastRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ForecastValidationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ForecastProviderError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (InsufficientHistoryError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
