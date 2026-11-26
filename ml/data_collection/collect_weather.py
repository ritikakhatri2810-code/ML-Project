"""Concurrent, checkpointed Open-Meteo ERA5 historical weather collector."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone as dt_timezone
from email.utils import parsedate_to_datetime
import json
import logging
import os
from pathlib import Path
import random
import tempfile
import threading
import time
from typing import Any, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm

from ml.data_collection.city_coordinates import (
    SUPPORTED_CITIES,
    CityCoordinate,
    resolve_city_names,
)

API_URL = "https://archive-api.open-meteo.com/v1/archive"
DEFAULT_TIMEZONE = "Asia/Kolkata"
DEFAULT_START_DATE = "2010-01-01"
DEFAULT_END_DATE = "2025-12-31"
DEFAULT_MODEL = "era5"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "india_weather_2010_2025.parquet"

DEFAULT_MAX_WORKERS = 2
DEFAULT_CONNECT_TIMEOUT = 10.0
DEFAULT_READ_TIMEOUT = 45.0
DEFAULT_MAX_RETRIES = 6
DEFAULT_BACKOFF_FACTOR = 5.0
DEFAULT_MAX_BACKOFF = 120.0
DEFAULT_MIN_RATE_LIMIT_DELAY = 15.0
DEFAULT_JITTER_RATIO = 0.25
DEFAULT_REQUEST_DELAY = 2.0
DEFAULT_PARQUET_COMPRESSION = "zstd"

DAILY_VARIABLES: tuple[str, ...] = (
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
    "cloud_cover_mean",
    "wind_speed_10m_max",
    "wind_speed_10m_mean",
    "wind_direction_10m_dominant",
    "pressure_msl_mean",
    "weather_code",
)

FLOAT32_VARIABLES: tuple[str, ...] = tuple(
    var for var in DAILY_VARIABLES if var != "weather_code"
)

OUTPUT_COLUMNS: tuple[str, ...] = (
    "city",
    "date",
    "latitude",
    "longitude",
    *DAILY_VARIABLES,
)

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})

logger = logging.getLogger("raincast.data_collection")


class WeatherAPIError(RuntimeError):
    """Raised when the Open-Meteo API returns an invalid or error response."""


class NonRetryableAPIError(WeatherAPIError):
    """Raised on non-retryable 4xx client errors where retrying will not succeed."""


class RetryableAPIError(WeatherAPIError):
    """Raised on retryable HTTP responses such as 429 or 5xx."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


class TqdmSafeStreamHandler(logging.StreamHandler):
    """Logging handler that writes via tqdm.write so progress bars stay intact."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure console logging using tqdm-safe output."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        handler = TqdmSafeStreamHandler()
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        root_logger.addHandler(handler)
        root_logger.setLevel(level)
    logger.setLevel(level)


class SharedRateLimiter:
    """Thread-safe pacing and global cooldown gate shared across all HTTP workers."""

    def __init__(self, request_delay: float = DEFAULT_REQUEST_DELAY) -> None:
        if request_delay < 0:
            raise ValueError("request_delay must be >= 0.")
        self.request_delay = float(request_delay)
        self._lock = threading.Lock()
        self._next_allowed_time = 0.0
        self._cooldown_until = 0.0
        self.rate_limit_events = 0

    def acquire(self) -> float:
        """Wait until both global spacing and any active 429 cooldown allow a request."""
        total_slept = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                wait_until = max(now, self._next_allowed_time, self._cooldown_until)
                sleep_for = wait_until - now
                self._next_allowed_time = wait_until + self.request_delay
                if sleep_for <= 0:
                    return total_slept
            time.sleep(sleep_for)
            total_slept += sleep_for
            # Only wait again if another worker extended _cooldown_until past wait_until.
            with self._lock:
                if self._cooldown_until <= wait_until:
                    return total_slept

    def notify_rate_limit(self, delay_seconds: float) -> float:
        """Apply a global cooldown so no worker bypasses an active HTTP 429 window."""
        wait_seconds = max(0.0, float(delay_seconds))
        with self._lock:
            now = time.monotonic()
            target = now + wait_seconds
            if target > self._cooldown_until:
                self._cooldown_until = target
            if target > self._next_allowed_time:
                self._next_allowed_time = target
            self.rate_limit_events += 1
            return max(0.0, self._cooldown_until - now)

    def current_cooldown_remaining(self) -> float:
        """Return remaining seconds in global cooldown, if any."""
        with self._lock:
            return max(0.0, self._cooldown_until - time.monotonic())


def validate_date_range(start_date: str, end_date: str) -> tuple[str, str]:
    """Validate ISO YYYY-MM-DD date strings and chronological ordering."""
    try:
        start = date.fromisoformat(start_date)
    except ValueError as exc:
        raise ValueError(
            f"Invalid start_date '{start_date}'. Expected YYYY-MM-DD."
        ) from exc

    try:
        end = date.fromisoformat(end_date)
    except ValueError as exc:
        raise ValueError(
            f"Invalid end_date '{end_date}'. Expected YYYY-MM-DD."
        ) from exc

    if start > end:
        raise ValueError(
            f"start_date ({start_date}) cannot be after end_date ({end_date})."
        )

    today = date.today()
    if end > today:
        raise ValueError(
            f"end_date ({end_date}) cannot be in the future (today is {today.isoformat()})."
        )

    return start.isoformat(), end.isoformat()


def normalize_timeout(
    timeout: float | tuple[float, float],
    connect_timeout: float | None = None,
) -> float | tuple[float, float]:
    """Validate and normalize request timeout (scalar or (connect, read) tuple)."""
    if isinstance(timeout, tuple):
        if len(timeout) != 2:
            raise ValueError("timeout tuple must contain exactly (connect, read) values.")
        c_timeout, r_timeout = float(timeout[0]), float(timeout[1])
        if c_timeout <= 0 or r_timeout <= 0:
            raise ValueError("Both connect and read timeouts must be positive.")
        return (c_timeout, r_timeout)

    r_timeout = float(timeout)
    if r_timeout <= 0:
        raise ValueError("timeout must be positive.")
    if connect_timeout is not None:
        c_timeout = float(connect_timeout)
        if c_timeout <= 0:
            raise ValueError("connect_timeout must be positive.")
        return (c_timeout, r_timeout)
    return r_timeout


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse an HTTP Retry-After header (seconds or HTTP-date) into delay seconds."""
    if not header_value:
        return None

    stripped = header_value.strip()
    if not stripped:
        return None

    try:
        seconds = float(stripped)
        return max(0.0, seconds)
    except ValueError:
        pass

    try:
        retry_dt = parsedate_to_datetime(stripped)
    except (TypeError, ValueError, IndexError):
        logger.warning("Could not parse Retry-After header value: %r", header_value)
        return None

    if retry_dt.tzinfo is None:
        retry_dt = retry_dt.replace(tzinfo=dt_timezone.utc)
    delta = (retry_dt - datetime.now(dt_timezone.utc)).total_seconds()
    return max(0.0, delta)


def compute_retry_delay(
    attempt: int,
    backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
    max_backoff: float = DEFAULT_MAX_BACKOFF,
    is_rate_limited: bool = False,
    retry_after: float | None = None,
    min_rate_limit_delay: float = DEFAULT_MIN_RATE_LIMIT_DELAY,
    jitter_ratio: float = DEFAULT_JITTER_RATIO,
) -> tuple[float, dict[str, float | None]]:
    """Compute retry wait seconds with Retry-After, exponential backoff, and positive jitter."""
    exp_delay = min(max_backoff, backoff_factor * (2 ** (attempt - 1)))
    base_delay = exp_delay

    if is_rate_limited:
        # Never retry immediately after HTTP 429, even when Retry-After is absent or 0.
        base_delay = max(base_delay, min_rate_limit_delay)

    if retry_after is not None:
        base_delay = max(base_delay, retry_after)

    jitter = 0.0
    if jitter_ratio > 0:
        jitter_max = max(0.5, base_delay * jitter_ratio)
        jitter = random.uniform(0.1 * jitter_max, jitter_max)
    elif is_rate_limited and base_delay <= 0:
        base_delay = min_rate_limit_delay

    total_delay = base_delay + jitter
    details: dict[str, float | None] = {
        "exponential_delay": round(exp_delay, 2),
        "retry_after": round(retry_after, 2) if retry_after is not None else None,
        "base_delay": round(base_delay, 2),
        "jitter": round(jitter, 2),
        "total_delay": round(total_delay, 2),
    }
    return total_delay, details


def create_session() -> requests.Session:
    """Create a requests Session without hidden urllib3 retries."""
    adapter = HTTPAdapter(max_retries=0)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "RainCast-AI/2.0"})
    return session


def _extract_error_reason(response: requests.Response) -> str | None:
    """Extract Open-Meteo JSON 'reason' field from an error response if available."""
    try:
        payload = response.json()
    except ValueError:
        return None
    if isinstance(payload, dict):
        reason = payload.get("reason")
        if isinstance(reason, str) and reason.strip():
            return reason.strip()
    return None


def validate_api_response(
    payload: Any,
    city_name: str,
    expected_variables: Sequence[str],
    expected_timezone: str,
) -> dict[str, Any]:
    """Validate structure, error flags, timezone, and daily variable lengths."""
    if not isinstance(payload, dict):
        raise WeatherAPIError(
            f"{city_name}: Expected JSON object response, got {type(payload).__name__}."
        )

    if payload.get("error"):
        reason = payload.get("reason", "Unknown API error")
        raise WeatherAPIError(f"{city_name}: Open-Meteo API error: {reason}")

    returned_tz = payload.get("timezone")
    if returned_tz != expected_timezone:
        logger.warning(
            "%s: API returned timezone '%s' (requested '%s').",
            city_name,
            returned_tz,
            expected_timezone,
        )

    daily = payload.get("daily")
    if not isinstance(daily, dict):
        raise WeatherAPIError(f"{city_name}: Missing or invalid 'daily' object in response.")

    dates = daily.get("time")
    if not isinstance(dates, list) or not dates:
        raise WeatherAPIError(f"{city_name}: Missing or empty 'daily.time' array.")

    expected_len = len(dates)
    for raw_date in dates:
        if not isinstance(raw_date, str):
            raise WeatherAPIError(f"{city_name}: Non-string date entry in 'daily.time': {raw_date!r}")
        try:
            date.fromisoformat(raw_date)
        except ValueError as exc:
            raise WeatherAPIError(
                f"{city_name}: Invalid ISO date '{raw_date}' in 'daily.time'."
            ) from exc

    for var in expected_variables:
        if var not in daily:
            raise WeatherAPIError(f"{city_name}: Missing daily variable '{var}' in API response.")
        values = daily[var]
        if not isinstance(values, list):
            raise WeatherAPIError(
                f"{city_name}: Daily variable '{var}' is not a list ({type(values).__name__})."
            )
        if len(values) != expected_len:
            raise WeatherAPIError(
                f"{city_name}: Length mismatch for '{var}' ({len(values)} != {expected_len})."
            )

    return payload


def apply_memory_efficient_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Apply compact numeric dtypes while preserving missing values and schema."""
    working = df.reindex(columns=list(OUTPUT_COLUMNS)).copy()
    working["city"] = working["city"].astype("string")
    working["date"] = pd.to_datetime(working["date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
    working["date"] = working["date"].astype("string")
    working["latitude"] = pd.to_numeric(working["latitude"], errors="raise").astype("float64")
    working["longitude"] = pd.to_numeric(working["longitude"], errors="raise").astype("float64")

    for var in FLOAT32_VARIABLES:
        working[var] = pd.to_numeric(working[var], errors="raise").astype("float32")

    weather_codes = pd.to_numeric(working["weather_code"], errors="raise")
    working["weather_code"] = weather_codes.astype("Int16")
    return working


def parse_city_dataframe(
    payload: dict[str, Any],
    city: CityCoordinate,
    variables: Sequence[str] = DAILY_VARIABLES,
) -> pd.DataFrame:
    """Convert a validated Open-Meteo JSON payload into a memory-efficient DataFrame."""
    daily = payload["daily"]
    dates = daily["time"]
    n_rows = len(dates)

    api_lat = payload.get("latitude")
    api_lon = payload.get("longitude")
    lat_value = float(api_lat) if api_lat is not None else city.latitude
    lon_value = float(api_lon) if api_lon is not None else city.longitude

    data: dict[str, Any] = {
        "city": [city.name] * n_rows,
        "date": dates,
        "latitude": [lat_value] * n_rows,
        "longitude": [lon_value] * n_rows,
    }
    for var in variables:
        # Preserve None/null values as-is without imputation or row dropping.
        data[var] = daily[var]

    df = pd.DataFrame(data)
    return apply_memory_efficient_dtypes(df)


def validate_city_date_coverage(
    df: pd.DataFrame,
    city_name: str,
    start_date: str,
    end_date: str,
    allow_extra: bool = False,
) -> None:
    """Validate that df has complete, unique daily coverage for [start_date, end_date]."""
    if df.empty:
        raise WeatherAPIError(f"{city_name}: Downloaded dataset is empty.")

    if not df["city"].astype(str).eq(city_name).all():
        raise WeatherAPIError(f"{city_name}: Unexpected city label(s) in city dataset.")

    if df["date"].duplicated().any():
        dup_count = int(df["date"].duplicated().sum())
        raise WeatherAPIError(f"{city_name}: Found {dup_count} duplicate date(s) after deduplication.")

    today_str = date.today().isoformat()
    future_dates = sorted(d for d in df["date"].astype(str) if d > today_str)
    if future_dates:
        raise WeatherAPIError(
            f"{city_name}: Contains {len(future_dates)} future date(s) beyond {today_str} "
            f"(e.g. {future_dates[0]})."
        )

    expected_dates = set(
        pd.date_range(start=start_date, end=end_date, freq="D").strftime("%Y-%m-%d")
    )
    actual_dates = set(df["date"].astype(str))
    missing_dates = sorted(expected_dates - actual_dates)
    extra_dates = sorted(actual_dates - expected_dates)

    if missing_dates:
        preview = ", ".join(missing_dates[:5])
        raise WeatherAPIError(
            f"{city_name}: Missing {len(missing_dates)} date(s) in {start_date}..{end_date} "
            f"(e.g. {preview})."
        )
    if extra_dates:
        if not allow_extra:
            raise WeatherAPIError(
                f"{city_name}: Contains {len(extra_dates)} unexpected date(s) outside "
                f"{start_date}..{end_date} (e.g. {extra_dates[0]})."
            )
        logger.debug(
            "%s: Contains %d date(s) outside %s..%s from prior range.",
            city_name,
            len(extra_dates),
            start_date,
            end_date,
        )


def fetch_city_weather(
    city: CityCoordinate,
    start_date: str,
    end_date: str,
    timezone: str = DEFAULT_TIMEZONE,
    model: str | None = DEFAULT_MODEL,
    variables: Sequence[str] = DAILY_VARIABLES,
    session: requests.Session | None = None,
    rate_limiter: SharedRateLimiter | None = None,
    timeout: float | tuple[float, float] = (DEFAULT_CONNECT_TIMEOUT, DEFAULT_READ_TIMEOUT),
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
    max_backoff: float = DEFAULT_MAX_BACKOFF,
    min_rate_limit_delay: float = DEFAULT_MIN_RATE_LIMIT_DELAY,
    jitter_ratio: float = DEFAULT_JITTER_RATIO,
) -> pd.DataFrame:
    """Fetch and validate historical daily weather data for one city."""
    norm_start, norm_end = validate_date_range(start_date, end_date)
    if max_retries < 1:
        raise ValueError("max_retries must be at least 1.")
    if backoff_factor <= 0:
        raise ValueError("backoff_factor must be positive.")
    if max_backoff < backoff_factor:
        raise ValueError("max_backoff must be >= backoff_factor.")
    if min_rate_limit_delay <= 0:
        raise ValueError("min_rate_limit_delay must be positive.")
    if jitter_ratio < 0:
        raise ValueError("jitter_ratio must be >= 0.")

    effective_timeout = normalize_timeout(timeout)
    owns_session = session is None
    active_session = session or create_session()

    params: dict[str, Any] = {
        "latitude": city.latitude,
        "longitude": city.longitude,
        "start_date": norm_start,
        "end_date": norm_end,
        "daily": ",".join(variables),
        "timezone": timezone,
    }
    if model:
        params["models"] = model

    last_error: Exception | None = None
    try:
        for attempt in range(1, max_retries + 1):
            if rate_limiter is not None:
                rate_limiter.acquire()

            try:
                response = active_session.get(
                    API_URL,
                    params=params,
                    timeout=effective_timeout,
                )

                if response.status_code in RETRYABLE_STATUS_CODES:
                    retry_after = parse_retry_after(response.headers.get("Retry-After"))
                    reason = _extract_error_reason(response)
                    detail = f" ({reason})" if reason else ""
                    raise RetryableAPIError(
                        f"{city.name}: HTTP {response.status_code}{detail}",
                        status_code=response.status_code,
                        retry_after=retry_after,
                    )

                if response.status_code >= 400:
                    reason = _extract_error_reason(response)
                    detail = f" - {reason}" if reason else ""
                    raise NonRetryableAPIError(
                        f"{city.name}: HTTP {response.status_code}{detail}"
                    )

                payload = response.json()
                validated = validate_api_response(
                    payload=payload,
                    city_name=city.name,
                    expected_variables=variables,
                    expected_timezone=timezone,
                )
                df = parse_city_dataframe(validated, city=city, variables=variables)
                validate_city_date_coverage(df, city.name, norm_start, norm_end)
                return df

            except NonRetryableAPIError:
                raise

            except RetryableAPIError as exc:
                last_error = exc
                if attempt >= max_retries:
                    break
                is_rate_limited = exc.status_code == 429
                delay, details = compute_retry_delay(
                    attempt=attempt,
                    backoff_factor=backoff_factor,
                    max_backoff=max_backoff,
                    is_rate_limited=is_rate_limited,
                    retry_after=exc.retry_after,
                    min_rate_limit_delay=min_rate_limit_delay,
                    jitter_ratio=jitter_ratio,
                )
                if is_rate_limited and rate_limiter is not None:
                    rate_limiter.notify_rate_limit(delay)
                logger.warning(
                    "%s: Attempt %d/%d failed [%s]. Waiting %.2fs before retry "
                    "(base=%.2fs, retry_after=%s, jitter=%.2fs).",
                    city.name,
                    attempt,
                    max_retries,
                    exc,
                    delay,
                    details["base_delay"],
                    f"{details['retry_after']:.2f}s"
                    if details["retry_after"] is not None
                    else "none",
                    details["jitter"],
                )
                time.sleep(delay)

            except requests.exceptions.ConnectTimeout as exc:
                last_error = exc
                if attempt >= max_retries:
                    break
                delay, details = compute_retry_delay(
                    attempt=attempt,
                    backoff_factor=backoff_factor,
                    max_backoff=max_backoff,
                    is_rate_limited=False,
                    retry_after=None,
                    min_rate_limit_delay=min_rate_limit_delay,
                    jitter_ratio=jitter_ratio,
                )
                logger.warning(
                    "%s: Attempt %d/%d hit connection timeout (%s). Waiting %.2fs before retry "
                    "(base=%.2fs, jitter=%.2fs).",
                    city.name,
                    attempt,
                    max_retries,
                    exc,
                    delay,
                    details["base_delay"],
                    details["jitter"],
                )
                time.sleep(delay)

            except requests.exceptions.ReadTimeout as exc:
                last_error = exc
                if attempt >= max_retries:
                    break
                delay, details = compute_retry_delay(
                    attempt=attempt,
                    backoff_factor=backoff_factor,
                    max_backoff=max_backoff,
                    is_rate_limited=False,
                    retry_after=None,
                    min_rate_limit_delay=min_rate_limit_delay,
                    jitter_ratio=jitter_ratio,
                )
                logger.warning(
                    "%s: Attempt %d/%d hit read timeout (%s). Waiting %.2fs before retry "
                    "(base=%.2fs, jitter=%.2fs).",
                    city.name,
                    attempt,
                    max_retries,
                    exc,
                    delay,
                    details["base_delay"],
                    details["jitter"],
                )
                time.sleep(delay)

            except (requests.RequestException, ValueError, WeatherAPIError) as exc:
                last_error = exc
                if attempt >= max_retries:
                    break
                delay, details = compute_retry_delay(
                    attempt=attempt,
                    backoff_factor=backoff_factor,
                    max_backoff=max_backoff,
                    is_rate_limited=False,
                    retry_after=None,
                    min_rate_limit_delay=min_rate_limit_delay,
                    jitter_ratio=jitter_ratio,
                )
                logger.warning(
                    "%s: Attempt %d/%d failed (%s). Waiting %.2fs before retry "
                    "(base=%.2fs, jitter=%.2fs).",
                    city.name,
                    attempt,
                    max_retries,
                    exc,
                    delay,
                    details["base_delay"],
                    details["jitter"],
                )
                time.sleep(delay)
    finally:
        if owns_session:
            active_session.close()

    raise WeatherAPIError(
        f"{city.name}: Failed after {max_retries} attempts. Last error: {last_error}"
    ) from last_error


def deduplicate_records(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Deduplicate records on (city, date) keeping the latest entry and sorting."""
    if df.empty:
        return pd.DataFrame(columns=list(OUTPUT_COLUMNS)), 0

    working = df.reindex(columns=list(OUTPUT_COLUMNS)).copy()
    working["date"] = pd.to_datetime(working["date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
    before_count = len(working)
    working = working.drop_duplicates(subset=["city", "date"], keep="last")
    removed = before_count - len(working)
    working = working.sort_values(by=["city", "date"], kind="mergesort").reset_index(drop=True)
    return apply_memory_efficient_dtypes(working), removed


def city_parquet_path(output_dir: Path, city_name: str) -> Path:
    """Return the Parquet part file path for a given city inside output_dir."""
    return output_dir / f"{city_name}.parquet"


def default_checkpoint_path(output_dir: Path) -> Path:
    """Return the default checkpoint JSON path stored outside the Parquet directory."""
    return output_dir.parent / f"{output_dir.stem}_checkpoint.json"


def save_parquet_atomic(
    df: pd.DataFrame,
    target_path: Path,
    compression: str = DEFAULT_PARQUET_COMPRESSION,
) -> None:
    """Write a DataFrame to Parquet atomically via a temporary sibling file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_df = apply_memory_efficient_dtypes(df)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target_path.parent,
            prefix=f".{target_path.stem}_",
            suffix=".tmp.parquet",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
        ordered_df.to_parquet(
            tmp_path,
            engine="pyarrow",
            compression=compression,
            index=False,
        )
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def save_city_parquet_incremental(
    city_df: pd.DataFrame,
    city_name: str,
    output_dir: Path,
    start_date: str,
    end_date: str,
    merge_existing: bool = True,
    compression: str = DEFAULT_PARQUET_COMPRESSION,
) -> tuple[Path, dict[str, Any], int]:
    """Save a single city's DataFrame incrementally to Parquet without rewriting other cities."""
    target_path = city_parquet_path(output_dir, city_name)
    duplicates_removed = 0

    if merge_existing and target_path.exists() and target_path.stat().st_size > 0:
        try:
            existing_df = pd.read_parquet(target_path)
            if not set(OUTPUT_COLUMNS).issubset(existing_df.columns):
                raise ValueError("Existing Parquet file is missing required schema columns.")
            combined = pd.concat([existing_df, city_df], ignore_index=True)
            final_df, duplicates_removed = deduplicate_records(combined)
            del existing_df, combined
        except Exception as exc:
            logger.warning(
                "%s: Existing Parquet %s could not be merged (%s); replacing with fresh data.",
                city_name,
                target_path,
                exc,
            )
            final_df, duplicates_removed = deduplicate_records(city_df)
    else:
        final_df, duplicates_removed = deduplicate_records(city_df)

    validate_city_date_coverage(
        final_df,
        city_name,
        start_date,
        end_date,
        allow_extra=merge_existing,
    )
    save_parquet_atomic(final_df, target_path, compression=compression)

    missing_by_col = {
        col: int(final_df[col].isna().sum()) for col in OUTPUT_COLUMNS
    }
    stats = {
        "rows": int(len(final_df)),
        "min_date": str(final_df["date"].min()),
        "max_date": str(final_df["date"].max()),
        "missing_cells": int(sum(missing_by_col[v] for v in DAILY_VARIABLES)),
        "missing_by_column": missing_by_col,
        "parquet_file": target_path.name,
        "size_bytes": int(target_path.stat().st_size),
        "updated_at": datetime.now(dt_timezone.utc).isoformat(),
    }
    del final_df
    return target_path, stats, duplicates_removed


def inspect_existing_city_parquet(
    city_path: Path,
    city_name: str,
    start_date: str,
    end_date: str,
) -> dict[str, Any] | None:
    """Validate an existing city Parquet file for full date coverage and zero duplicates."""
    if not city_path.exists() or city_path.stat().st_size == 0:
        return None

    try:
        meta = pq.read_metadata(city_path)
        schema_names = set(pq.read_schema(city_path).names)
        if not set(OUTPUT_COLUMNS).issubset(schema_names):
            return None

        # Load only city and date columns first for minimal memory footprint.
        key_df = pd.read_parquet(city_path, columns=["city", "date"])
        if key_df.empty or not key_df["city"].astype(str).eq(city_name).all():
            return None
        if key_df["date"].duplicated().any():
            return None

        expected_dates = set(
            pd.date_range(start=start_date, end=end_date, freq="D").strftime("%Y-%m-%d")
        )
        actual_dates = set(key_df["date"].astype(str))
        if not expected_dates.issubset(actual_dates):
            return None

        min_date = str(key_df["date"].min())
        max_date = str(key_df["date"].max())
        row_count = int(meta.num_rows)
        del key_df

        # Compute missingness per column from Parquet row-group statistics when available.
        missing_by_col: dict[str, int] = {col: 0 for col in OUTPUT_COLUMNS}
        col_idx_map = {name: idx for idx, name in enumerate(pq.read_schema(city_path).names)}
        for rg_idx in range(meta.num_row_groups):
            rg = meta.row_group(rg_idx)
            for col in OUTPUT_COLUMNS:
                col_meta = rg.column(col_idx_map[col])
                if col_meta.is_stats_set and col_meta.statistics.null_count is not None:
                    missing_by_col[col] += int(col_meta.statistics.null_count)

        return {
            "rows": row_count,
            "min_date": min_date,
            "max_date": max_date,
            "missing_cells": int(sum(missing_by_col[v] for v in DAILY_VARIABLES)),
            "missing_by_column": missing_by_col,
            "parquet_file": city_path.name,
            "size_bytes": int(city_path.stat().st_size),
        }
    except Exception as exc:
        logger.warning("%s: Existing Parquet %s invalid (%s); will re-fetch.", city_name, city_path, exc)
        return None


def load_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    """Load checkpoint JSON if present, otherwise return an empty checkpoint structure."""
    if not checkpoint_path.exists() or checkpoint_path.stat().st_size == 0:
        return {"completed_cities": {}, "failed_cities": {}}
    try:
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"completed_cities": {}, "failed_cities": {}}
        data.setdefault("completed_cities", {})
        data.setdefault("failed_cities", {})
        return data
    except Exception as exc:
        logger.warning("Failed to read checkpoint %s (%s); starting fresh metadata.", checkpoint_path, exc)
        return {"completed_cities": {}, "failed_cities": {}}


def save_checkpoint_atomic(checkpoint: dict[str, Any], checkpoint_path: Path) -> None:
    """Persist checkpoint JSON atomically."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=checkpoint_path.parent,
            prefix=f".{checkpoint_path.stem}_",
            suffix=".tmp.json",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(checkpoint, tmp_file, indent=2, sort_keys=True)
        os.replace(tmp_path, checkpoint_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def consolidate_parquet_dataset(
    dataset_dir: str | Path,
    output_file: str | Path,
    compression: str = DEFAULT_PARQUET_COMPRESSION,
) -> Path:
    """Stream per-city Parquet files into a single Parquet file with low memory usage."""
    source_dir = Path(dataset_dir)
    target_file = Path(output_file)
    part_files = sorted(source_dir.glob("*.parquet"))
    if not part_files:
        raise FileNotFoundError(f"No Parquet part files found in {source_dir}")

    target_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    writer: pq.ParquetWriter | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target_file.parent,
            prefix=f".{target_file.stem}_",
            suffix=".tmp.parquet",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)

        first_table = pq.read_table(part_files[0])
        writer = pq.ParquetWriter(tmp_path, first_table.schema, compression=compression)
        writer.write_table(first_table)
        del first_table

        for part_path in part_files[1:]:
            table = pq.read_table(part_path)
            writer.write_table(table)
            del table

        writer.close()
        writer = None
        os.replace(tmp_path, target_file)
        return target_file
    finally:
        if writer is not None:
            writer.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def build_collection_summary(
    per_city_stats: dict[str, dict[str, Any]],
    start_date: str,
    end_date: str,
    timezone: str,
    model: str | None,
    max_workers: int,
    cities_requested: list[str],
    cities_fetched: list[str],
    cities_skipped_existing: list[str],
    cities_succeeded: list[str],
    cities_failed: dict[str, str],
    duplicates_removed: int,
    rate_limit_events: int,
    output_path: Path,
    checkpoint_path: Path,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Generate a structured summary from per-city metadata without loading full dataset."""
    total_rows = sum(stats["rows"] for stats in per_city_stats.values())
    total_bytes = sum(stats.get("size_bytes", 0) for stats in per_city_stats.values())
    min_dates = [stats["min_date"] for stats in per_city_stats.values() if stats.get("min_date")]
    max_dates = [stats["max_date"] for stats in per_city_stats.values() if stats.get("max_date")]

    missing_by_col = {col: 0 for col in OUTPUT_COLUMNS}
    for stats in per_city_stats.values():
        col_missing = stats.get("missing_by_column", {})
        for col in OUTPUT_COLUMNS:
            missing_by_col[col] += int(col_missing.get(col, 0))

    per_city_compact = {
        city_name: {
            "rows": stats["rows"],
            "min_date": stats["min_date"],
            "max_date": stats["max_date"],
            "missing_cells": stats["missing_cells"],
            "size_bytes": stats.get("size_bytes", 0),
        }
        for city_name, stats in sorted(per_city_stats.items())
    }

    return {
        "api_url": API_URL,
        "model": model,
        "start_date": start_date,
        "end_date": end_date,
        "timezone": timezone,
        "max_workers": max_workers,
        "cities_requested": cities_requested,
        "cities_fetched": sorted(cities_fetched),
        "cities_skipped_existing": sorted(cities_skipped_existing),
        "cities_succeeded": sorted(cities_succeeded),
        "cities_failed": cities_failed,
        "total_rows": int(total_rows),
        "total_parquet_bytes": int(total_bytes),
        "duplicates_removed": int(duplicates_removed),
        "rate_limit_events": int(rate_limit_events),
        "actual_min_date": min(min_dates) if min_dates else None,
        "actual_max_date": max(max_dates) if max_dates else None,
        "missing_values_total": int(sum(missing_by_col[v] for v in DAILY_VARIABLES)),
        "missing_values_by_column": missing_by_col,
        "per_city": per_city_compact,
        "output_path": str(output_path),
        "checkpoint_path": str(checkpoint_path),
        "elapsed_seconds": round(elapsed_seconds, 2),
    }


def log_summary(summary: dict[str, Any]) -> None:
    """Log a readable collection summary report."""
    size_mb = summary["total_parquet_bytes"] / (1024 * 1024)
    logger.info("=" * 68)
    logger.info("WEATHER COLLECTION SUMMARY")
    logger.info("=" * 68)
    logger.info(
        "Dataset / Model      : %s (%s to %s, tz=%s)",
        summary["model"] or "default",
        summary["start_date"],
        summary["end_date"],
        summary["timezone"],
    )
    logger.info(
        "Concurrency          : %d worker(s) | HTTP 429 events=%d",
        summary["max_workers"],
        summary["rate_limit_events"],
    )
    logger.info(
        "Cities succeeded     : %d/%d (fetched=%d, skipped/resumed=%d)",
        len(summary["cities_succeeded"]),
        len(summary["cities_requested"]),
        len(summary["cities_fetched"]),
        len(summary["cities_skipped_existing"]),
    )
    if summary["cities_failed"]:
        logger.error("Cities failed        : %s", summary["cities_failed"])
    logger.info("Total rows stored    : %d", summary["total_rows"])
    logger.info("Parquet disk size    : %.2f MB (%d bytes)", size_mb, summary["total_parquet_bytes"])
    logger.info("Duplicates removed   : %d", summary["duplicates_removed"])
    logger.info("Missing values total : %d", summary["missing_values_total"])
    logger.info("Output Parquet dir   : %s", summary["output_path"])
    logger.info("Checkpoint file      : %s", summary["checkpoint_path"])
    logger.info("Elapsed time         : %.2fs", summary["elapsed_seconds"])
    logger.info("=" * 68)


def collect_weather_data(
    cities: Sequence[str] | None = None,
    collect_all: bool = False,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    timezone: str = DEFAULT_TIMEZONE,
    model: str | None = DEFAULT_MODEL,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
    max_workers: int = DEFAULT_MAX_WORKERS,
    timeout: float | tuple[float, float] = (DEFAULT_CONNECT_TIMEOUT, DEFAULT_READ_TIMEOUT),
    max_retries: int = DEFAULT_MAX_RETRIES,
    backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
    max_backoff: float = DEFAULT_MAX_BACKOFF,
    min_rate_limit_delay: float = DEFAULT_MIN_RATE_LIMIT_DELAY,
    jitter_ratio: float = DEFAULT_JITTER_RATIO,
    request_delay: float = DEFAULT_REQUEST_DELAY,
    compression: str = DEFAULT_PARQUET_COMPRESSION,
    summary_output: str | Path | None = None,
    allow_partial: bool = False,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Concurrently collect daily ERA5 weather data with incremental Parquet output and resume."""
    configure_logging()
    started = time.monotonic()
    norm_start, norm_end = validate_date_range(start_date, end_date)
    effective_timeout = normalize_timeout(timeout)

    if max_workers < 1:
        raise ValueError("max_workers must be at least 1.")
    if request_delay < 0:
        raise ValueError("request_delay must be >= 0.")

    if collect_all and cities:
        raise ValueError("Specify either 'cities' or 'collect_all=True', not both.")
    if collect_all:
        target_cities = resolve_city_names(SUPPORTED_CITIES)
    elif cities:
        target_cities = resolve_city_names(cities)
    else:
        raise ValueError("Specify at least one city or set collect_all=True.")

    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_checkpoint = (
        Path(checkpoint_path) if checkpoint_path is not None else default_checkpoint_path(output_dir)
    )

    if resume:
        checkpoint = load_checkpoint(resolved_checkpoint)
    else:
        checkpoint = {"completed_cities": {}, "failed_cities": {}}

    checkpoint.update(
        {
            "start_date": norm_start,
            "end_date": norm_end,
            "timezone": timezone,
            "model": model,
            "output_path": str(output_dir),
        }
    )

    cities_to_fetch: list[CityCoordinate] = []
    cities_skipped_existing: list[str] = []
    cities_fetched: list[str] = []
    cities_succeeded: list[str] = []
    cities_failed: dict[str, str] = {}
    per_city_stats: dict[str, dict[str, Any]] = {}
    duplicates_removed = 0

    for city in target_cities:
        city_file = city_parquet_path(output_dir, city.name)
        if resume:
            existing_stats = inspect_existing_city_parquet(
                city_path=city_file,
                city_name=city.name,
                start_date=norm_start,
                end_date=norm_end,
            )
            if existing_stats is not None:
                cities_skipped_existing.append(city.name)
                cities_succeeded.append(city.name)
                per_city_stats[city.name] = existing_stats
                checkpoint["completed_cities"][city.name] = existing_stats
                checkpoint["failed_cities"].pop(city.name, None)
                continue
        elif city_file.exists():
            city_file.unlink()
        cities_to_fetch.append(city)

    save_checkpoint_atomic(checkpoint, resolved_checkpoint)

    logger.info(
        "Starting Open-Meteo collection: %d target cities (%d skipped via checkpoint, %d to fetch) | "
        "%s to %s | model=%s | workers=%d | request_delay=%.2fs.",
        len(target_cities),
        len(cities_skipped_existing),
        len(cities_to_fetch),
        norm_start,
        norm_end,
        model or "default",
        max_workers,
        request_delay,
    )

    rate_limiter = SharedRateLimiter(request_delay=request_delay)
    thread_local = threading.local()
    sessions_lock = threading.Lock()
    created_sessions: list[requests.Session] = []
    persist_lock = threading.Lock()

    def get_worker_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = create_session()
            thread_local.session = sess
            with sessions_lock:
                created_sessions.append(sess)
        return sess

    def process_city(city: CityCoordinate) -> tuple[str, dict[str, Any], int]:
        session = get_worker_session()
        city_df = fetch_city_weather(
            city=city,
            start_date=norm_start,
            end_date=norm_end,
            timezone=timezone,
            model=model,
            variables=DAILY_VARIABLES,
            session=session,
            rate_limiter=rate_limiter,
            timeout=effective_timeout,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            max_backoff=max_backoff,
            min_rate_limit_delay=min_rate_limit_delay,
            jitter_ratio=jitter_ratio,
        )
        with persist_lock:
            part_path, stats, dupes_removed = save_city_parquet_incremental(
                city_df=city_df,
                city_name=city.name,
                output_dir=output_dir,
                start_date=norm_start,
                end_date=norm_end,
                merge_existing=resume,
                compression=compression,
            )
            checkpoint["completed_cities"][city.name] = stats
            checkpoint["failed_cities"].pop(city.name, None)
            save_checkpoint_atomic(checkpoint, resolved_checkpoint)
        del city_df
        return str(part_path), stats, dupes_removed

    worker_count = min(max_workers, max(1, len(cities_to_fetch)))
    try:
        with tqdm(
            total=len(target_cities),
            initial=len(cities_skipped_existing),
            desc="Collecting ERA5 weather",
            unit="city",
            disable=not show_progress,
            dynamic_ncols=True,
        ) as pbar:
            pbar.set_postfix(
                ok=len(cities_succeeded),
                skip=len(cities_skipped_existing),
                fail=0,
                r429=0,
            )
            if cities_to_fetch:
                with ThreadPoolExecutor(max_workers=worker_count) as executor:
                    future_to_city = {
                        executor.submit(process_city, city): city
                        for city in cities_to_fetch
                    }
                    for future in as_completed(future_to_city):
                        city = future_to_city[future]
                        try:
                            part_path, stats, dupes_removed = future.result()
                            cities_fetched.append(city.name)
                            cities_succeeded.append(city.name)
                            per_city_stats[city.name] = stats
                            duplicates_removed += dupes_removed
                            logger.info(
                                "Saved %s (%d rows, %.1f KB, dupes=%d) -> %s",
                                city.name,
                                stats["rows"],
                                stats["size_bytes"] / 1024,
                                dupes_removed,
                                part_path,
                            )
                        except Exception as exc:
                            logger.error("%s failed: %s", city.name, exc)
                            cities_failed[city.name] = str(exc)
                            with persist_lock:
                                checkpoint["failed_cities"][city.name] = str(exc)
                                save_checkpoint_atomic(checkpoint, resolved_checkpoint)
                        finally:
                            pbar.update(1)
                            pbar.set_postfix(
                                ok=len(cities_succeeded),
                                skip=len(cities_skipped_existing),
                                fail=len(cities_failed),
                                r429=rate_limiter.rate_limit_events,
                            )
    finally:
        for sess in created_sessions:
            sess.close()

    elapsed = time.monotonic() - started
    summary = build_collection_summary(
        per_city_stats=per_city_stats,
        start_date=norm_start,
        end_date=norm_end,
        timezone=timezone,
        model=model,
        max_workers=max_workers,
        cities_requested=[c.name for c in target_cities],
        cities_fetched=cities_fetched,
        cities_skipped_existing=cities_skipped_existing,
        cities_succeeded=cities_succeeded,
        cities_failed=cities_failed,
        duplicates_removed=duplicates_removed,
        rate_limit_events=rate_limiter.rate_limit_events,
        output_path=output_dir,
        checkpoint_path=resolved_checkpoint,
        elapsed_seconds=elapsed,
    )
    log_summary(summary)

    if summary_output is not None:
        summary_path = Path(summary_output)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Saved collection summary JSON to %s", summary_path)

    if cities_failed and not allow_partial:
        raise WeatherAPIError(
            f"Collection failed for {len(cities_failed)} city/cities: {cities_failed}"
        )

    if not cities_succeeded:
        raise WeatherAPIError("No weather data collected for any requested city.")

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for concurrent historical weather collection."""
    parser = argparse.ArgumentParser(
        description="Concurrently collect ERA5 daily weather data to incremental Parquet."
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument(
        "--cities",
        nargs="+",
        help="One or more city names to collect (e.g. --cities Delhi Mumbai).",
    )
    target_group.add_argument(
        "--all",
        action="store_true",
        dest="collect_all",
        help=f"Collect data for all {len(SUPPORTED_CITIES)} supported Indian cities.",
    )
    parser.add_argument(
        "--start-date",
        default=DEFAULT_START_DATE,
        help=f"Inclusive start date in YYYY-MM-DD (default: {DEFAULT_START_DATE}).",
    )
    parser.add_argument(
        "--end-date",
        default=DEFAULT_END_DATE,
        help=f"Inclusive end date in YYYY-MM-DD (default: {DEFAULT_END_DATE}).",
    )
    parser.add_argument(
        "--timezone",
        default=DEFAULT_TIMEZONE,
        help=f"IANA timezone for daily aggregation (default: {DEFAULT_TIMEZONE}).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Open-Meteo reanalysis model (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help=f"Output incremental Parquet directory path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="Optional path to checkpoint JSON file.",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing checkpoint/Parquet files (default: enabled).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ignore checkpoint and overwrite city Parquet files for requested cities.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"Number of concurrent HTTP workers (default: {DEFAULT_MAX_WORKERS}).",
    )
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=DEFAULT_CONNECT_TIMEOUT,
        help=f"HTTP connect timeout in seconds (default: {DEFAULT_CONNECT_TIMEOUT}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_READ_TIMEOUT,
        help=f"HTTP read timeout in seconds (default: {DEFAULT_READ_TIMEOUT}).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Maximum retry attempts per city (default: {DEFAULT_MAX_RETRIES}).",
    )
    parser.add_argument(
        "--backoff-factor",
        type=float,
        default=DEFAULT_BACKOFF_FACTOR,
        help=f"Base exponential backoff in seconds (default: {DEFAULT_BACKOFF_FACTOR}).",
    )
    parser.add_argument(
        "--max-backoff",
        type=float,
        default=DEFAULT_MAX_BACKOFF,
        help=f"Maximum exponential backoff cap in seconds (default: {DEFAULT_MAX_BACKOFF}).",
    )
    parser.add_argument(
        "--min-rate-limit-delay",
        type=float,
        default=DEFAULT_MIN_RATE_LIMIT_DELAY,
        help=f"Minimum delay in seconds after HTTP 429 (default: {DEFAULT_MIN_RATE_LIMIT_DELAY}).",
    )
    parser.add_argument(
        "--jitter-ratio",
        type=float,
        default=DEFAULT_JITTER_RATIO,
        help=f"Random jitter ratio added to retry delays (default: {DEFAULT_JITTER_RATIO}).",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=DEFAULT_REQUEST_DELAY,
        help=f"Global delay in seconds between API requests (default: {DEFAULT_REQUEST_DELAY}).",
    )
    parser.add_argument(
        "--compression",
        default=DEFAULT_PARQUET_COMPRESSION,
        help=f"Parquet compression codec (default: {DEFAULT_PARQUET_COMPRESSION}).",
    )
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Optional path to save collection summary as JSON.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Exit 0 after saving succeeded cities even if some cities fail.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bar.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    configure_logging()
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    effective_resume = False if args.overwrite else args.resume
    effective_model = args.model.strip() if args.model else None

    try:
        effective_timeout = normalize_timeout(
            timeout=args.timeout,
            connect_timeout=args.connect_timeout,
        )
        collect_weather_data(
            cities=args.cities,
            collect_all=args.collect_all,
            start_date=args.start_date,
            end_date=args.end_date,
            timezone=args.timezone,
            model=effective_model,
            output_path=args.output,
            checkpoint_path=args.checkpoint_path,
            resume=effective_resume,
            max_workers=args.workers,
            timeout=effective_timeout,
            max_retries=args.max_retries,
            backoff_factor=args.backoff_factor,
            max_backoff=args.max_backoff,
            min_rate_limit_delay=args.min_rate_limit_delay,
            jitter_ratio=args.jitter_ratio,
            request_delay=args.request_delay,
            compression=args.compression,
            summary_output=args.summary_output,
            allow_partial=args.allow_partial,
            show_progress=not args.no_progress,
        )
    except Exception as exc:
        logger.error("Collection aborted: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
