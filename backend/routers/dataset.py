"""Dataset metadata and historical ERA5 observations endpoints."""

from __future__ import annotations

from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.config import Settings, get_settings
from backend.schemas import DatasetInfoResponse, HistoricalObservationsResponse
from backend.services.dataset_service import get_dataset_info, get_historical_observations

router = APIRouter(tags=["dataset"])


@router.get("/dataset", response_model=DatasetInfoResponse)
def get_dataset(
    settings: Settings = Depends(get_settings),
) -> DatasetInfoResponse:
    """Return ERA5 historical dataset metadata, verified quality info, and city coverage."""
    return get_dataset_info(settings=settings)


@router.get("/history", response_model=HistoricalObservationsResponse)
def get_history(
    city: str = Query(default="Delhi", description="Supported city name."),
    start_date: date | None = Query(default=None, description="Inclusive start date (YYYY-MM-DD)."),
    end_date: date | None = Query(default=None, description="Inclusive end date (YYYY-MM-DD)."),
    limit: int = Query(default=366, ge=1, le=2000, description="Max daily observations returned."),
    settings: Settings = Depends(get_settings),
) -> HistoricalObservationsResponse:
    """Return actual archived ERA5 daily observations for a city and date range."""
    try:
        return get_historical_observations(
            city_name=city,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
            settings=settings,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
