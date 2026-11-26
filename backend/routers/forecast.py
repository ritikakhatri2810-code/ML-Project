"""Live multi-day Open-Meteo weather forecast endpoints."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.schemas import ForecastDailyResponse, ForecastResponse
from backend.services.forecast_service import (
    ForecastProviderError,
    ForecastProviderTimeoutError,
    ForecastRateLimitError,
    ForecastService,
    ForecastValidationError,
    get_forecast_service,
)

router = APIRouter(tags=["forecast"])


def _handle_forecast_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, ForecastProviderTimeoutError):
        return HTTPException(status_code=504, detail=str(exc))
    if isinstance(exc, ForecastRateLimitError):
        return HTTPException(status_code=429, detail=str(exc))
    if isinstance(exc, ForecastValidationError):
        return HTTPException(status_code=502, detail=str(exc))
    if isinstance(exc, ForecastProviderError):
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


@router.get("/forecast/{city}", response_model=ForecastResponse)
async def get_city_forecast(
    city: str,
    forecast_days: int = Query(default=16, ge=1, le=16),
    forecast_service: ForecastService = Depends(get_forecast_service),
) -> ForecastResponse:
    """Return up to 16 days of live Open-Meteo provider weather forecasts for a city."""
    try:
        return await forecast_service.get_forecast(city_name=city, forecast_days=forecast_days)
    except Exception as exc:
        raise _handle_forecast_error(exc) from exc


@router.get("/forecast/{city}/daily", response_model=ForecastDailyResponse)
async def get_city_daily_forecast(
    city: str,
    target_date: date | None = Query(
        default=None,
        description="Optional forecast date (YYYY-MM-DD) within the returned horizon.",
    ),
    forecast_days: int = Query(default=16, ge=1, le=16),
    forecast_service: ForecastService = Depends(get_forecast_service),
) -> ForecastDailyResponse:
    """Return daily Open-Meteo forecast entries, optionally filtered to target_date."""
    try:
        return await forecast_service.get_daily_forecast(
            city_name=city,
            target_date=target_date,
            forecast_days=forecast_days,
        )
    except Exception as exc:
        raise _handle_forecast_error(exc) from exc
