"""Locations endpoint exposing cities and historical ERA5 Parquet availability."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from backend.config import Settings, get_settings
from backend.schemas import LocationsResponse
from backend.services.dataset_service import list_available_locations
from ml.data_collection.city_coordinates import SUPPORTED_CITIES

router = APIRouter(tags=["locations"])


@router.get("/locations", response_model=LocationsResponse)
def get_locations(
    only_available: bool = Query(
        default=False,
        description="When true, return only cities with a validated Parquet file.",
    ),
    search: str | None = Query(default=None, description="Filter by city name or region."),
    settings: Settings = Depends(get_settings),
) -> LocationsResponse:
    """Return cities with read-only historical Parquet coverage metadata."""
    items, available_count, trained_count = list_available_locations(
        settings=settings,
        only_available=only_available,
        search=search,
    )
    return LocationsResponse(
        available_count=available_count,
        trained_count=trained_count,
        total_supported_count=len(SUPPORTED_CITIES),
        locations=items,
    )
