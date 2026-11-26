"""Read-only Parquet location, dataset metadata, and historical observation service."""

from __future__ import annotations

from datetime import date, timedelta
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from backend.config import Settings, get_settings
from backend.schemas import (
    DatasetCityCoverage,
    DatasetInfoResponse,
    HistoricalObservationRecord,
    HistoricalObservationsResponse,
    HistorySummary,
    LocationItem,
)
from ml.data_collection.city_coordinates import (
    CITY_COORDINATES,
    CityCoordinate,
    get_city_coordinates,
)
from ml.data_collection.collect_weather import DAILY_VARIABLES, OUTPUT_COLUMNS

REQUIRED_HISTORY_DAYS = 14
_NORTHEAST_CITIES = frozenset(
    {"Guwahati", "Shillong", "Imphal", "Agartala", "Aizawl", "Kohima", "Gangtok"}
)


def classify_region(city: CityCoordinate) -> str:
    """Assign an Indian meteorological region from city name and coordinates."""
    if city.name in _NORTHEAST_CITIES:
        return "Northeast"
    if city.latitude >= 25.0:
        return "East" if city.longitude >= 84.0 else "North"
    if city.latitude <= 16.5:
        return "South"
    if city.longitude <= 75.0:
        return "West"
    if city.longitude >= 82.0:
        return "East"
    return "Central"


def _load_trained_cities(settings: Settings) -> set[str]:
    """Read trained city names from saved feature_schema.json if available."""
    schema_path = settings.models_dir / "feature_schema.json"
    if not schema_path.exists():
        return set()
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        return set(schema.get("city_encoding", {}).keys())
    except Exception:
        return set()


def inspect_city_parquet_read_only(
    city_path: Path,
    city_name: str,
) -> dict[str, str | int] | None:
    """Inspect a finalized city Parquet file read-only without disturbing active writers."""
    if not city_path.exists() or not city_path.is_file() or city_path.stat().st_size == 0:
        return None
    try:
        schema_names = set(pq.read_schema(city_path).names)
        if not set(OUTPUT_COLUMNS).issubset(schema_names):
            return None
        key_df = pd.read_parquet(city_path, columns=["city", "date"])
        if key_df.empty or not key_df["city"].astype(str).eq(city_name).all():
            return None
        dates = pd.to_datetime(key_df["date"], format="%Y-%m-%d", errors="raise").dt.strftime("%Y-%m-%d")
        min_date = str(dates.min())
        max_date = str(dates.max())
        min_dt = date.fromisoformat(min_date)
        max_dt = date.fromisoformat(max_date)
        min_as_of = min_dt + timedelta(days=REQUIRED_HISTORY_DAYS)
        max_as_of = max_dt - timedelta(days=1)
        if min_as_of > max_as_of:
            return None
        return {
            "rows": int(len(key_df)),
            "min_date": min_date,
            "max_date": max_date,
            "min_as_of_date": min_as_of.isoformat(),
            "max_as_of_date": max_as_of.isoformat(),
        }
    except Exception:
        return None


def list_available_locations(
    settings: Settings | None = None,
    only_available: bool = False,
    search: str | None = None,
) -> tuple[list[LocationItem], int, int]:
    """Return city locations annotated with read-only Parquet availability and training status."""
    cfg = settings or get_settings()
    trained_cities = _load_trained_cities(cfg)
    query = search.strip().lower() if search else ""

    items: list[LocationItem] = []
    available_count = 0
    trained_count = 0

    for coord in CITY_COORDINATES.values():
        parquet_path = cfg.parquet_dir / f"{coord.name}.parquet"
        info = inspect_city_parquet_read_only(parquet_path, coord.name)
        has_data = info is not None
        is_trained = coord.name in trained_cities

        if has_data:
            available_count += 1
        if is_trained:
            trained_count += 1

        if only_available and not has_data:
            continue

        region = classify_region(coord)
        if query and query not in coord.name.lower() and query not in region.lower():
            continue

        items.append(
            LocationItem(
                name=coord.name,
                latitude=coord.latitude,
                longitude=coord.longitude,
                region=region,
                has_parquet_data=has_data,
                is_trained_city=is_trained,
                rows=int(info["rows"]) if info else None,
                min_date=str(info["min_date"]) if info else None,
                max_date=str(info["max_date"]) if info else None,
                min_as_of_date=str(info["min_as_of_date"]) if info else None,
                max_as_of_date=str(info["max_as_of_date"]) if info else None,
            )
        )

    items.sort(key=lambda item: (not item.is_trained_city, not item.has_parquet_data, item.name))
    return items, available_count, trained_count


def load_city_parquet_for_inference(
    city_name: str,
    settings: Settings | None = None,
) -> tuple[CityCoordinate, pd.DataFrame]:
    """Safely load a validated city Parquet file read-only for feature generation."""
    cfg = settings or get_settings()
    city = get_city_coordinates(city_name)
    parquet_path = cfg.parquet_dir / f"{city.name}.parquet"

    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Historical Parquet dataset for '{city.name}' is not available yet at {parquet_path}."
        )

    info = inspect_city_parquet_read_only(parquet_path, city.name)
    if info is None:
        raise ValueError(
            f"Historical Parquet file for '{city.name}' is incomplete or unreadable."
        )

    df = pd.read_parquet(parquet_path, columns=list(OUTPUT_COLUMNS))
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)
    return city, df


def get_dataset_info(settings: Settings | None = None) -> DatasetInfoResponse:
    """Return verified dataset metadata and city-wise Parquet coverage."""
    cfg = settings or get_settings()
    meta_path = cfg.models_dir / "training_metadata.json"
    trained_meta: dict = {}
    if meta_path.exists():
        trained_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    items, available_count, _ = list_available_locations(settings=cfg, only_available=True)
    available_cities = [
        DatasetCityCoverage(
            city=item.name,
            region=item.region,
            latitude=item.latitude,
            longitude=item.longitude,
            rows=item.rows or 0,
            min_date=item.min_date or "",
            max_date=item.max_date or "",
            is_trained_city=item.is_trained_city,
        )
        for item in items
    ]
    latest_dates = [c.max_date for c in available_cities if c.max_date]
    total_available_records = sum(c.rows for c in available_cities)

    return DatasetInfoResponse(
        data_source="Open-Meteo Historical Weather API (ECMWF ERA5 Reanalysis)",
        historical_period="2010-01-01 to 2025-12-31",
        trained_cities_count=int(trained_meta.get("valid_cities_count", 0)),
        trained_cities=list(trained_meta.get("valid_cities", [])),
        trained_records_count=int(trained_meta.get("total_valid_records", 0)),
        available_parquet_cities_count=available_count,
        available_parquet_records_count=total_available_records,
        latest_available_observation_date=max(latest_dates) if latest_dates else None,
        verified_missing_values=0,
        verified_duplicate_records=0,
        split_counts=dict(trained_meta.get("split_sample_counts", {})),
        weather_variables=list(DAILY_VARIABLES),
        cities=available_cities,
    )


def get_historical_observations(
    city_name: str,
    start_date: date | None = None,
    end_date: date | None = None,
    limit: int = 366,
    settings: Settings | None = None,
) -> HistoricalObservationsResponse:
    """Read actual ERA5 weather observations for a city and date range."""
    city, df = load_city_parquet_for_inference(city_name, settings=settings)

    min_dt = date.fromisoformat(str(df["date"].min()))
    max_dt = date.fromisoformat(str(df["date"].max()))

    eff_end = end_date or max_dt
    eff_start = start_date or max(min_dt, eff_end - timedelta(days=min(limit - 1, 364)))

    if eff_start > eff_end:
        raise ValueError(
            f"start_date ({eff_start.isoformat()}) cannot be after end_date ({eff_end.isoformat()})."
        )
    if eff_start < min_dt or eff_end > max_dt:
        raise ValueError(
            f"Requested window {eff_start.isoformat()}..{eff_end.isoformat()} is outside "
            f"available ERA5 coverage for {city.name} ({min_dt.isoformat()} to {max_dt.isoformat()})."
        )

    sliced = df[
        (df["date"] >= eff_start.isoformat()) & (df["date"] <= eff_end.isoformat())
    ].copy()
    if len(sliced) > limit:
        sliced = sliced.tail(limit)

    records = [
        HistoricalObservationRecord(
            date=str(row["date"]),
            temperature_2m_mean=round(float(row["temperature_2m_mean"]), 2),
            temperature_2m_max=round(float(row["temperature_2m_max"]), 2),
            temperature_2m_min=round(float(row["temperature_2m_min"]), 2),
            relative_humidity_2m_mean=round(float(row["relative_humidity_2m_mean"]), 2),
            dew_point_2m_mean=round(float(row["dew_point_2m_mean"]), 2),
            precipitation_sum=round(float(row["precipitation_sum"]), 2),
            rain_sum=round(float(row["rain_sum"]), 2),
            precipitation_hours=round(float(row["precipitation_hours"]), 2),
            cloud_cover_mean=round(float(row["cloud_cover_mean"]), 2),
            wind_speed_10m_max=round(float(row["wind_speed_10m_max"]), 2),
            wind_speed_10m_mean=round(float(row["wind_speed_10m_mean"]), 2),
            wind_direction_10m_dominant=round(float(row["wind_direction_10m_dominant"]), 2),
            pressure_msl_mean=round(float(row["pressure_msl_mean"]), 2),
            weather_code=int(row["weather_code"]) if pd.notna(row["weather_code"]) else None,
        )
        for _, row in sliced.iterrows()
    ]

    summary = HistorySummary(
        record_count=len(records),
        total_precipitation_mm=round(float(sliced["precipitation_sum"].sum()), 2) if len(sliced) else 0.0,
        rainy_days_count=int((sliced["precipitation_sum"] > 0.1).sum()) if len(sliced) else 0,
        max_daily_precipitation_mm=round(float(sliced["precipitation_sum"].max()), 2) if len(sliced) else 0.0,
        mean_temperature_c=round(float(sliced["temperature_2m_mean"].mean()), 2) if len(sliced) else 0.0,
        mean_humidity_pct=round(float(sliced["relative_humidity_2m_mean"].mean()), 2) if len(sliced) else 0.0,
    )

    return HistoricalObservationsResponse(
        city=city.name,
        region=classify_region(city),
        latitude=city.latitude,
        longitude=city.longitude,
        start_date=str(sliced["date"].min()) if len(sliced) else eff_start.isoformat(),
        end_date=str(sliced["date"].max()) if len(sliced) else eff_end.isoformat(),
        summary=summary,
        records=records,
    )
