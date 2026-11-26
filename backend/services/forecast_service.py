"""Async Open-Meteo Forecast API client with TTL caching and strict validation."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone as dt_timezone
import logging
import time
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pandas as pd

from backend.schemas import (
    ForecastDailyResponse,
    ForecastDayItem,
    ForecastResponse,
)
from backend.services.dataset_service import classify_region
from ml.data_collection.city_coordinates import get_city_coordinates
from ml.data_collection.collect_weather import DAILY_VARIABLES, OUTPUT_COLUMNS

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_TIMEZONE = "Asia/Kolkata"
DEFAULT_FORECAST_DAYS = 16
DEFAULT_CACHE_TTL_SECONDS = 900.0  # 15 minutes

FORECAST_DAILY_VARIABLES: tuple[str, ...] = (
    "precipitation_sum",
    "precipitation_probability_max",
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "wind_speed_10m_max",
    "relative_humidity_2m_mean",
    "weather_code",
)

WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear Sky",
    1: "Mainly Clear",
    2: "Partly Cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing Rime Fog",
    51: "Light Drizzle",
    53: "Moderate Drizzle",
    55: "Dense Drizzle",
    56: "Freezing Drizzle",
    57: "Dense Freezing Drizzle",
    61: "Slight Rain",
    63: "Moderate Rain",
    65: "Heavy Rain",
    66: "Freezing Rain",
    67: "Heavy Freezing Rain",
    71: "Slight Snow",
    73: "Moderate Snow",
    75: "Heavy Snow",
    77: "Snow Grains",
    80: "Slight Rain Showers",
    81: "Moderate Rain Showers",
    82: "Violent Rain Showers",
    85: "Slight Snow Showers",
    86: "Heavy Snow Showers",
    95: "Thunderstorm",
    96: "Thunderstorm with Hail",
    99: "Severe Thunderstorm with Hail",
}

logger = logging.getLogger("raincast.backend.forecast")


class ForecastProviderError(RuntimeError):
    """Raised when the upstream Open-Meteo Forecast API fails."""


class ForecastProviderTimeoutError(ForecastProviderError):
    """Raised on upstream Open-Meteo connect/read timeout."""


class ForecastRateLimitError(ForecastProviderError):
    """Raised when Open-Meteo returns HTTP 429 Too Many Requests."""


class ForecastValidationError(ForecastProviderError):
    """Raised when the Open-Meteo payload is missing required fields or malformed."""


def describe_weather_code(code: int | None) -> str:
    """Map WMO weather code to a human-readable weather condition label."""
    if code is None:
        return "Unknown"
    return WMO_WEATHER_CODES.get(int(code), f"Weather Code {code}")


class ForecastService:
    """Async Open-Meteo Forecast API service with short-TTL caching."""

    def __init__(
        self,
        cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
        connect_timeout: float = 5.0,
        read_timeout: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.cache_ttl_seconds = float(cache_ttl_seconds)
        self.timeout = httpx.Timeout(timeout=read_timeout, connect=connect_timeout)
        self.transport = transport
        self._forecast_cache: dict[tuple[str, int], tuple[float, ForecastResponse]] = {}
        self._recent_obs_cache: dict[str, tuple[float, pd.DataFrame, str]] = {}
        self._lock = asyncio.Lock()

    def clear_cache(self) -> None:
        self._forecast_cache.clear()
        self._recent_obs_cache.clear()

    async def _fetch_json(self, params: dict[str, Any]) -> dict[str, Any]:
        """Execute async GET request to Open-Meteo with explicit timeouts & error mapping."""
        client_kwargs: dict[str, Any] = {
            "timeout": self.timeout,
            "headers": {"User-Agent": "RainCast-AI/1.0"},
        }
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                response = await client.get(OPEN_METEO_FORECAST_URL, params=params)
        except httpx.TimeoutException as exc:
            logger.warning("Open-Meteo forecast timeout: %s", exc)
            raise ForecastProviderTimeoutError(
                "Timed out waiting for Open-Meteo Weather Forecast API."
            ) from exc
        except httpx.RequestError as exc:
            logger.warning("Open-Meteo forecast network error: %s", exc)
            raise ForecastProviderError(
                f"Unable to reach Open-Meteo Weather Forecast API: {exc}"
            ) from exc

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            hint = f" (Retry-After: {retry_after}s)" if retry_after else ""
            raise ForecastRateLimitError(
                f"Open-Meteo Weather Forecast API rate limit exceeded{hint}."
            )

        if response.status_code >= 400:
            detail = ""
            try:
                err_body = response.json()
                if isinstance(err_body, dict) and err_body.get("reason"):
                    detail = f": {err_body['reason']}"
            except ValueError:
                pass
            raise ForecastProviderError(
                f"Open-Meteo returned HTTP {response.status_code}{detail}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ForecastValidationError("Open-Meteo returned invalid JSON.") from exc

        if not isinstance(payload, dict):
            raise ForecastValidationError("Expected JSON object from Open-Meteo.")
        if payload.get("error"):
            raise ForecastValidationError(
                f"Open-Meteo error: {payload.get('reason', 'unknown')}"
            )
        return payload

    @staticmethod
    def _validate_daily_block(
        payload: dict[str, Any],
        required_vars: tuple[str, ...],
    ) -> dict[str, list[Any]]:
        """Validate daily object, time array, and required variable arrays."""
        daily = payload.get("daily")
        if not isinstance(daily, dict):
            raise ForecastValidationError("Missing 'daily' object in Open-Meteo response.")

        times = daily.get("time")
        if not isinstance(times, list) or not times:
            raise ForecastValidationError("Missing or empty 'daily.time' in Open-Meteo response.")

        expected_len = len(times)
        for t in times:
            if not isinstance(t, str):
                raise ForecastValidationError(f"Invalid date entry in 'daily.time': {t!r}")
            date.fromisoformat(t)

        for var in required_vars:
            if var not in daily:
                raise ForecastValidationError(
                    f"Missing required forecast variable '{var}' in Open-Meteo response."
                )
            arr = daily[var]
            if not isinstance(arr, list) or len(arr) != expected_len:
                raise ForecastValidationError(
                    f"Invalid or mismatched length for forecast variable '{var}'."
                )

        return daily

    async def get_forecast(
        self,
        city_name: str,
        forecast_days: int = DEFAULT_FORECAST_DAYS,
    ) -> ForecastResponse:
        """Fetch and validate up to 16 days of Open-Meteo weather forecasts for a city."""
        if forecast_days < 1 or forecast_days > 16:
            raise ValueError("forecast_days must be between 1 and 16.")

        city = get_city_coordinates(city_name)
        cache_key = (city.name, forecast_days)

        async with self._lock:
            cached = self._forecast_cache.get(cache_key)
            if cached is not None:
                expires_at, cached_resp = cached
                if time.monotonic() < expires_at:
                    return cached_resp.model_copy(update={"cached": True})

            payload = await self._fetch_json(
                {
                    "latitude": city.latitude,
                    "longitude": city.longitude,
                    "daily": ",".join(FORECAST_DAILY_VARIABLES),
                    "forecast_days": forecast_days,
                    "timezone": DEFAULT_TIMEZONE,
                }
            )
            daily = self._validate_daily_block(payload, FORECAST_DAILY_VARIABLES)
            times = daily["time"]

            days: list[ForecastDayItem] = []
            for i, raw_date in enumerate(times):
                w_code_raw = daily["weather_code"][i]
                w_code = int(w_code_raw) if w_code_raw is not None else None
                prob_raw = daily["precipitation_probability_max"][i]
                days.append(
                    ForecastDayItem(
                        date=date.fromisoformat(raw_date),
                        precipitation_sum=(
                            round(float(daily["precipitation_sum"][i]), 2)
                            if daily["precipitation_sum"][i] is not None
                            else None
                        ),
                        precipitation_probability_max=(
                            int(round(float(prob_raw))) if prob_raw is not None else None
                        ),
                        temperature_2m_max=(
                            round(float(daily["temperature_2m_max"][i]), 2)
                            if daily["temperature_2m_max"][i] is not None
                            else None
                        ),
                        temperature_2m_min=(
                            round(float(daily["temperature_2m_min"][i]), 2)
                            if daily["temperature_2m_min"][i] is not None
                            else None
                        ),
                        temperature_2m_mean=(
                            round(float(daily["temperature_2m_mean"][i]), 2)
                            if daily["temperature_2m_mean"][i] is not None
                            else None
                        ),
                        wind_speed_10m_max=(
                            round(float(daily["wind_speed_10m_max"][i]), 2)
                            if daily["wind_speed_10m_max"][i] is not None
                            else None
                        ),
                        relative_humidity_2m_mean=(
                            round(float(daily["relative_humidity_2m_mean"][i]), 1)
                            if daily["relative_humidity_2m_mean"][i] is not None
                            else None
                        ),
                        weather_code=w_code,
                        weather_condition=describe_weather_code(w_code),
                    )
                )

            fetched_at = datetime.now(dt_timezone.utc).isoformat()
            result = ForecastResponse(
                city=city.name,
                latitude=float(payload.get("latitude", city.latitude)),
                longitude=float(payload.get("longitude", city.longitude)),
                region=classify_region(city),
                timezone=str(payload.get("timezone", DEFAULT_TIMEZONE)),
                fetched_at_utc=fetched_at,
                cached=False,
                forecast_days=len(days),
                start_date=days[0].date,
                end_date=days[-1].date,
                days=days,
                disclaimer=(
                    "Live weather model forecast provided by Open-Meteo "
                    "(not generated by RainCast AI XGBoost models)."
                ),
            )
            self._forecast_cache[cache_key] = (
                time.monotonic() + self.cache_ttl_seconds,
                result,
            )
            return result

    async def get_daily_forecast(
        self,
        city_name: str,
        target_date: date | None = None,
        forecast_days: int = DEFAULT_FORECAST_DAYS,
    ) -> ForecastDailyResponse:
        """Return full daily forecast or filter to a specific target_date within horizon."""
        forecast = await self.get_forecast(city_name, forecast_days=forecast_days)
        if target_date is not None:
            if target_date < forecast.start_date or target_date > forecast.end_date:
                raise ValueError(
                    f"Requested date {target_date.isoformat()} is outside the available "
                    f"Open-Meteo forecast horizon ({forecast.start_date.isoformat()} to "
                    f"{forecast.end_date.isoformat()})."
                )
            filtered = [day for day in forecast.days if day.date == target_date]
            if not filtered:
                raise ValueError(
                    f"No forecast entry available for {target_date.isoformat()}."
                )
        else:
            filtered = forecast.days

        return ForecastDailyResponse(
            city=forecast.city,
            fetched_at_utc=forecast.fetched_at_utc,
            cached=forecast.cached,
            start_date=forecast.start_date,
            end_date=forecast.end_date,
            days=filtered,
        )

    async def fetch_recent_observations_for_live_ml(
        self,
        city_name: str,
    ) -> tuple[pd.DataFrame, str]:
        """Fetch latest usable 16-day daily observations matching all 14 training columns."""
        city = get_city_coordinates(city_name)

        async with self._lock:
            cached = self._recent_obs_cache.get(city.name)
            if cached is not None:
                expires_at, cached_df, cached_ts = cached
                if time.monotonic() < expires_at:
                    return cached_df.copy(), cached_ts

            payload = await self._fetch_json(
                {
                    "latitude": city.latitude,
                    "longitude": city.longitude,
                    "daily": ",".join(DAILY_VARIABLES),
                    "past_days": 16,
                    "forecast_days": 1,
                    "timezone": DEFAULT_TIMEZONE,
                }
            )
            daily = self._validate_daily_block(payload, DAILY_VARIABLES)
            times = daily["time"]
            n_rows = len(times)

            data: dict[str, Any] = {
                "city": [city.name] * n_rows,
                "date": times,
                "latitude": [float(payload.get("latitude", city.latitude))] * n_rows,
                "longitude": [float(payload.get("longitude", city.longitude))] * n_rows,
            }
            for var in DAILY_VARIABLES:
                data[var] = daily[var]

            df = pd.DataFrame(data).reindex(columns=list(OUTPUT_COLUMNS))
            today_ist = datetime.now(ZoneInfo(DEFAULT_TIMEZONE)).date().isoformat()
            df = df[df["date"] <= today_ist].sort_values("date").reset_index(drop=True)

            # Drop trailing today row only if any required variable on today is incomplete/null.
            if not df.empty and df.iloc[-1]["date"] == today_ist:
                if df.iloc[-1][list(DAILY_VARIABLES)].isna().any():
                    df = df.iloc[:-1].reset_index(drop=True)

            if len(df) < 15:
                raise ForecastValidationError(
                    f"Only {len(df)} usable recent daily observation(s) available for {city.name}; "
                    "at least 15 consecutive days are required for XGBoost 14-day lag features."
                )

            # Validate the final 15 rows contain zero missing values across all 14 required inputs.
            tail_15 = df.iloc[-15:]
            if tail_15[list(DAILY_VARIABLES)].isna().any().any():
                missing_cols = [
                    col for col in DAILY_VARIABLES if tail_15[col].isna().any()
                ]
                raise ForecastValidationError(
                    f"Recent observations for {city.name} are missing required model inputs "
                    f"in {missing_cols}; cannot run live ML inference safely."
                )

            fetched_at = datetime.now(dt_timezone.utc).isoformat()
            self._recent_obs_cache[city.name] = (
                time.monotonic() + self.cache_ttl_seconds,
                df.copy(),
                fetched_at,
            )
            return df, fetched_at


_forecast_service: ForecastService | None = None


def get_forecast_service() -> ForecastService:
    """Return singleton ForecastService instance."""
    global _forecast_service
    if _forecast_service is None:
        _forecast_service = ForecastService()
    return _forecast_service
