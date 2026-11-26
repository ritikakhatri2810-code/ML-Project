"""Unit and integration tests for RainCast AI weather data collector."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import json
from pathlib import Path
import threading
import time
from unittest.mock import patch

import pandas as pd
import pytest
import requests

from ml.data_collection.city_coordinates import (
    CITY_COORDINATES,
    SUPPORTED_CITIES,
    get_city_coordinates,
)
from ml.data_collection.collect_weather import (
    DAILY_VARIABLES,
    OUTPUT_COLUMNS,
    SharedRateLimiter,
    WeatherAPIError,
    city_parquet_path,
    collect_weather_data,
    compute_retry_delay,
    consolidate_parquet_dataset,
    deduplicate_records,
    fetch_city_weather,
    parse_retry_after,
    save_city_parquet_incremental,
    validate_city_date_coverage,
)


def make_open_meteo_payload(
    dates: list[str],
    latitude: float = 28.6139,
    longitude: float = 77.2090,
    include_nulls: bool = False,
) -> dict:
    """Build a realistic Open-Meteo daily JSON response payload."""
    daily: dict[str, list] = {"time": dates}
    for idx, var in enumerate(DAILY_VARIABLES):
        if var == "weather_code":
            vals = [None if (include_nulls and i == 0) else (i % 4) for i in range(len(dates))]
        else:
            vals = [
                None if (include_nulls and i == 0) else round(10.0 + idx + i * 0.25, 2)
                for i in range(len(dates))
            ]
        daily[var] = vals

    return {
        "latitude": latitude,
        "longitude": longitude,
        "timezone": "Asia/Kolkata",
        "daily": daily,
    }


class FakeResponse:
    """Minimal requests.Response test double."""

    def __init__(self, status_code: int, payload: dict | None = None, headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self) -> dict:
        if self._payload is None:
            raise ValueError("No JSON body")
        return self._payload


def test_city_coordinates_has_100_unique_cities() -> None:
    assert len(SUPPORTED_CITIES) == 100
    assert len(CITY_COORDINATES) == 100
    assert len({c.lower() for c in SUPPORTED_CITIES}) == 100
    assert get_city_coordinates("delhi").name == "Delhi"
    assert get_city_coordinates("Thiruvananthapuram").name == "Thiruvananthapuram"


def test_retry_after_and_exponential_backoff_with_jitter() -> None:
    assert parse_retry_after("30") == 30.0
    assert parse_retry_after("2.5") == 2.5
    assert parse_retry_after("0") == 0.0

    future = datetime.now(timezone.utc) + timedelta(seconds=25)
    parsed_http_date = parse_retry_after(format_datetime(future, usegmt=True))
    assert parsed_http_date is not None
    assert 20.0 <= parsed_http_date <= 26.0

    # HTTP 429 must never retry immediately even if Retry-After is absent or 0.
    delay_no_header, details_no_header = compute_retry_delay(
        attempt=1,
        backoff_factor=5.0,
        max_backoff=120.0,
        is_rate_limited=True,
        retry_after=0.0,
        min_rate_limit_delay=15.0,
        jitter_ratio=0.25,
    )
    assert delay_no_header >= 15.0
    assert details_no_header["jitter"] > 0

    # Retry-After larger than backoff must be strictly honored.
    delay_with_header, details_with_header = compute_retry_delay(
        attempt=1,
        backoff_factor=5.0,
        max_backoff=120.0,
        is_rate_limited=True,
        retry_after=45.0,
        min_rate_limit_delay=15.0,
        jitter_ratio=0.25,
    )
    assert delay_with_header >= 45.0
    assert details_with_header["retry_after"] == 45.0
    assert details_with_header["jitter"] > 0

    # Exponential growth on attempt 3 (5 * 2^2 = 20s).
    delay_exp, details_exp = compute_retry_delay(
        attempt=3,
        backoff_factor=5.0,
        max_backoff=120.0,
        is_rate_limited=False,
        retry_after=None,
        min_rate_limit_delay=15.0,
        jitter_ratio=0.25,
    )
    assert details_exp["exponential_delay"] == 20.0
    assert delay_exp >= 20.0


def test_fetch_retries_429_and_timeouts_with_global_cooldown(caplog: pytest.LogCaptureFixture) -> None:
    limiter = SharedRateLimiter(request_delay=0.0)
    sleeps: list[float] = []
    captured_params: list[dict] = []

    responses = [
        FakeResponse(
            429,
            {"error": True, "reason": "Minutely API request limit exceeded"},
            {"Retry-After": "12"},
        ),
        requests.exceptions.ConnectTimeout("connect timeout"),
        requests.exceptions.ReadTimeout("read timeout"),
        FakeResponse(200, make_open_meteo_payload(["2025-01-01", "2025-01-02"], include_nulls=True)),
    ]
    idx = {"val": 0}

    def fake_get(self, url, params=None, timeout=None):
        captured_params.append(dict(params))
        item = responses[idx["val"]]
        idx["val"] += 1
        if isinstance(item, Exception):
            raise item
        return item

    with (
        caplog.at_level("WARNING"),
        patch("requests.Session.get", fake_get),
        patch("ml.data_collection.collect_weather.time.sleep", side_effect=sleeps.append),
    ):
        df = fetch_city_weather(
            city=get_city_coordinates("Delhi"),
            start_date="2025-01-01",
            end_date="2025-01-02",
            model="era5",
            rate_limiter=limiter,
            max_retries=5,
            backoff_factor=5.0,
            min_rate_limit_delay=15.0,
        )

    assert len(df) == 2
    assert captured_params[0]["models"] == "era5"
    assert limiter.rate_limit_events == 1
    assert limiter.current_cooldown_remaining() > 0.0
    # Attempt 2 also observes the active global cooldown in rate_limiter.acquire(),
    # while fetch_city_weather slept once per retryable failure (3 retries total).
    assert len(sleeps) >= 3
    assert sleeps[0] >= 15.0
    assert any(s >= 10.0 for s in sleeps[1:])
    assert any(s >= 20.0 for s in sleeps[1:])
    assert pd.isna(df.loc[0, "temperature_2m_mean"])
    assert pd.isna(df.loc[0, "weather_code"])
    assert "Waiting" in caplog.text


def test_concurrent_collection_uses_worker_pool_and_thread_local_sessions(tmp_path: Path) -> None:
    out_dir = tmp_path / "weather.parquet"
    cities = ["Delhi", "Mumbai", "Kolkata", "Chennai"]
    dates = ["2025-01-01", "2025-01-02", "2025-01-03"]

    thread_ids: set[int] = set()
    session_ids: set[int] = set()
    active_count = {"n": 0, "max": 0}
    lock = threading.Lock()

    def fake_get(self, url, params=None, timeout=None):
        with lock:
            thread_ids.add(threading.get_ident())
            session_ids.add(id(self))
            active_count["n"] += 1
            active_count["max"] = max(active_count["max"], active_count["n"])
        time.sleep(0.05)
        with lock:
            active_count["n"] -= 1
        return FakeResponse(200, make_open_meteo_payload(dates, params["latitude"], params["longitude"]))

    with patch("requests.Session.get", fake_get):
        summary = collect_weather_data(
            cities=cities,
            start_date="2025-01-01",
            end_date="2025-01-03",
            output_path=out_dir,
            max_workers=2,
            request_delay=0.0,
            show_progress=False,
        )

    assert summary["max_workers"] == 2
    assert summary["cities_succeeded"] == sorted(cities)
    assert summary["total_rows"] == 12
    assert len(thread_ids) == 2
    assert len(session_ids) == 2
    assert active_count["max"] == 2

    combined = pd.read_parquet(out_dir)
    assert tuple(combined.columns) == OUTPUT_COLUMNS
    assert len(combined) == 12
    assert not combined.duplicated(subset=["city", "date"]).any()


def test_immediate_parquet_save_and_checkpoint_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "weather.parquet"
    ckpt_path = tmp_path / "weather_checkpoint.json"
    dates = ["2025-01-01", "2025-01-02"]

    requested_cities: list[str] = []
    coord_to_city = {
        round(get_city_coordinates(name).latitude, 4): name
        for name in ["Delhi", "Mumbai", "Kolkata"]
    }

    def fake_get_partial(self, url, params=None, timeout=None):
        city_name = coord_to_city[round(params["latitude"], 4)]
        requested_cities.append(city_name)
        if city_name == "Kolkata":
            return FakeResponse(429, {"error": True, "reason": "Rate limit"})
        return FakeResponse(200, make_open_meteo_payload(dates, params["latitude"], params["longitude"]))

    with (
        patch("requests.Session.get", fake_get_partial),
        patch("ml.data_collection.collect_weather.time.sleep"),
    ):
        with pytest.raises(WeatherAPIError):
            collect_weather_data(
                cities=["Delhi", "Mumbai", "Kolkata"],
                start_date="2025-01-01",
                end_date="2025-01-02",
                output_path=out_dir,
                checkpoint_path=ckpt_path,
                max_workers=2,
                max_retries=1,
                request_delay=0.0,
                show_progress=False,
            )

    # Delhi and Mumbai must already be saved immediately to Parquet and checkpoint.
    assert city_parquet_path(out_dir, "Delhi").exists()
    assert city_parquet_path(out_dir, "Mumbai").exists()
    assert not city_parquet_path(out_dir, "Kolkata").exists()

    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    assert set(ckpt["completed_cities"].keys()) == {"Delhi", "Mumbai"}
    assert "Kolkata" in ckpt["failed_cities"]

    # Resume with Kolkata now succeeding: Delhi and Mumbai must be skipped.
    requested_cities.clear()

    def fake_get_resume(self, url, params=None, timeout=None):
        city_name = coord_to_city[round(params["latitude"], 4)]
        requested_cities.append(city_name)
        return FakeResponse(200, make_open_meteo_payload(dates, params["latitude"], params["longitude"]))

    with patch("requests.Session.get", fake_get_resume):
        summary = collect_weather_data(
            cities=["Delhi", "Mumbai", "Kolkata"],
            start_date="2025-01-01",
            end_date="2025-01-02",
            output_path=out_dir,
            checkpoint_path=ckpt_path,
            resume=True,
            max_workers=2,
            request_delay=0.0,
            show_progress=False,
        )

    assert requested_cities == ["Kolkata"]
    assert summary["cities_skipped_existing"] == ["Delhi", "Mumbai"]
    assert summary["cities_fetched"] == ["Kolkata"]
    assert summary["total_rows"] == 6

    single_file = consolidate_parquet_dataset(out_dir, tmp_path / "consolidated.parquet")
    df_all = pd.read_parquet(single_file)
    assert len(df_all) == 6
    assert not df_all.duplicated(subset=["city", "date"]).any()


def test_deduplication_and_date_coverage_validation(tmp_path: Path) -> None:
    out_dir = tmp_path / "dedup.parquet"
    delhi = get_city_coordinates("Delhi")

    row_day1_old = make_open_meteo_payload(["2025-01-01", "2025-01-02"])
    df1 = pd.DataFrame(
        {
            "city": ["Delhi", "Delhi", "Delhi"],
            "date": ["2025-01-01", "2025-01-01", "2025-01-02"],
            "latitude": [delhi.latitude] * 3,
            "longitude": [delhi.longitude] * 3,
            **{
                var: ([1.0, 9.0, 2.0] if var != "weather_code" else [0, 3, 1])
                for var in DAILY_VARIABLES
            },
        }
    )
    deduped, removed = deduplicate_records(df1)
    assert removed == 1
    assert len(deduped) == 2
    assert deduped.loc[deduped["date"] == "2025-01-01", "temperature_2m_mean"].iloc[0] == 9.0

    # Incremental merge with overlapping date must not create duplicates.
    _, _, merged_removed = save_city_parquet_incremental(
        city_df=deduped,
        city_name="Delhi",
        output_dir=out_dir,
        start_date="2025-01-01",
        end_date="2025-01-02",
    )
    assert merged_removed == 0

    df_overlap = deduped[deduped["date"] == "2025-01-02"].copy()
    _, stats2, merged_removed2 = save_city_parquet_incremental(
        city_df=df_overlap,
        city_name="Delhi",
        output_dir=out_dir,
        start_date="2025-01-01",
        end_date="2025-01-02",
        merge_existing=True,
    )
    assert merged_removed2 == 1
    assert stats2["rows"] == 2

    # Missing date in coverage check must raise WeatherAPIError.
    with pytest.raises(WeatherAPIError, match="Missing 1 date"):
        validate_city_date_coverage(
            df_overlap,
            city_name="Delhi",
            start_date="2025-01-01",
            end_date="2025-01-02",
        )

    # Extra/future dates outside requested range must raise WeatherAPIError when allow_extra=False.
    df_future = pd.concat(
        [
            deduped,
            deduped.iloc[[0]].assign(date="2099-01-01"),
        ],
        ignore_index=True,
    )
    with pytest.raises(WeatherAPIError, match="future date"):
        validate_city_date_coverage(
            df_future,
            city_name="Delhi",
            start_date="2025-01-01",
            end_date="2025-01-02",
        )
    assert row_day1_old["timezone"] == "Asia/Kolkata"


def test_corrupted_parquet_detected_and_recovered_on_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "corrupt_recovery.parquet"
    out_dir.mkdir(parents=True, exist_ok=True)
    corrupt_file = city_parquet_path(out_dir, "Delhi")
    corrupt_file.write_bytes(b"NOT_A_VALID_PARQUET_FILE_12345")

    dates = ["2025-01-01", "2025-01-02"]

    def fake_get(self, url, params=None, timeout=None):
        return FakeResponse(200, make_open_meteo_payload(dates, params["latitude"], params["longitude"]))

    with patch("requests.Session.get", fake_get):
        summary = collect_weather_data(
            cities=["Delhi"],
            start_date="2025-01-01",
            end_date="2025-01-02",
            output_path=out_dir,
            resume=True,
            max_workers=2,
            request_delay=0.0,
            show_progress=False,
        )

    assert summary["cities_fetched"] == ["Delhi"]
    assert summary["cities_skipped_existing"] == []
    recovered_df = pd.read_parquet(corrupt_file)
    assert len(recovered_df) == 2
    assert tuple(recovered_df.columns) == OUTPUT_COLUMNS


def test_shared_rate_limiter_propagates_429_cooldown_across_threads() -> None:
    limiter = SharedRateLimiter(request_delay=0.02)
    timestamps: list[float] = []
    lock = threading.Lock()

    def worker(trigger_429: bool) -> None:
        limiter.acquire()
        if trigger_429:
            limiter.notify_rate_limit(0.15)
        else:
            time.sleep(0.03)
            limiter.acquire()
            with lock:
                timestamps.append(time.monotonic())

    start = time.monotonic()
    t1 = threading.Thread(target=worker, args=(True,))
    t2 = threading.Thread(target=worker, args=(False,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    elapsed = time.monotonic() - start
    assert elapsed >= 0.14
    assert len(timestamps) == 1


def test_existing_delhi_csv_preserved() -> None:
    delhi_csv = Path("/home/smasher/Desktop/RainCast-AI/data/raw/india_weather_2015_2025.csv")
    assert delhi_csv.exists()
    df = pd.read_csv(delhi_csv)
    assert len(df) == 10
    assert df["city"].unique().tolist() == ["Delhi"]
    assert tuple(df.columns) == OUTPUT_COLUMNS
