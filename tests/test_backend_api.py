"""Integration and validation tests for the RainCast AI FastAPI backend."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import json

from fastapi.testclient import TestClient
import httpx

from backend.config import Settings, get_settings
from backend.main import create_app
from backend.services.forecast_service import ForecastService, get_forecast_service
from backend.services.model_service import ModelService, get_model_service
from ml.data_collection.collect_weather import DAILY_VARIABLES


def _real_client() -> TestClient:
    app = create_app()
    return TestClient(app)


def test_health_endpoint_loads_real_models() -> None:
    client = _real_client()
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["models_loaded"] is True
    assert data["classifier_loaded"] is True
    assert data["regressor_loaded"] is True
    assert data["feature_count"] == 69
    assert data["decision_threshold"] == 0.55
    assert data["trained_cities_count"] == 9
    assert data["available_cities_count"] >= 9


def test_locations_and_dataset_endpoints() -> None:
    client = _real_client()
    loc_resp = client.get("/api/locations?only_available=true")
    assert loc_resp.status_code == 200
    loc_data = loc_resp.json()
    assert loc_data["available_count"] >= 9
    assert loc_data["trained_count"] == 9
    assert loc_data["total_supported_count"] == 100

    names = {item["name"]: item for item in loc_data["locations"]}
    assert "Delhi" in names
    assert names["Delhi"]["is_trained_city"] is True
    assert names["Delhi"]["min_as_of_date"] == "2010-01-15"
    assert names["Delhi"]["max_as_of_date"] == "2025-12-30"

    ds_resp = client.get("/api/dataset")
    assert ds_resp.status_code == 200
    ds = ds_resp.json()
    assert ds["trained_cities_count"] == 9
    assert ds["trained_records_count"] == 52596
    assert ds["available_parquet_cities_count"] >= 9
    assert ds["verified_missing_values"] == 0
    assert ds["verified_duplicate_records"] == 0
    assert len(ds["weather_variables"]) == 14


def test_models_overview_features_metrics_and_plots_endpoints() -> None:
    client = _real_client()

    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    models_data = models_resp.json()
    assert models_data["models_loaded"] is True
    assert models_data["feature_count"] == 69
    assert models_data["decision_threshold"] == 0.55
    assert len(models_data["trained_cities"]) == 9

    feat_resp = client.get("/api/models/features")
    assert feat_resp.status_code == 200
    feat_data = feat_resp.json()
    assert feat_data["feature_count"] == 69
    assert len(feat_data["features"]) == 69
    assert feat_data["features"][0]["name"] == "latitude"

    metrics_resp = client.get("/api/models/metrics")
    assert metrics_resp.status_code == 200
    metrics = metrics_resp.json()
    assert metrics["models_loaded"] is True
    assert metrics["classification_report"]["decision_threshold"] == 0.55
    assert metrics["classification_report"]["test_metrics"]["accuracy"] == 0.872
    assert metrics["classification_report"]["test_metrics"]["roc_auc"] == 0.9425
    assert metrics["regression_report"]["test_metrics"]["mae_mm"] == 2.7936
    assert metrics["regression_report"]["test_metrics"]["r2_score"] == 0.3557
    assert "float32" in metrics["audit_note"]

    for plot_name in ("confusion_matrix", "feature_importance", "actual_vs_predicted"):
        plot_resp = client.get(f"/api/models/plots/{plot_name}")
        assert plot_resp.status_code == 200
        assert plot_resp.headers["content-type"] == "image/png"
        assert len(plot_resp.content) > 1000

    avp_resp = client.get("/api/models/actual-vs-predicted?max_samples=200")
    assert avp_resp.status_code == 200
    avp = avp_resp.json()
    assert avp["total_test_samples"] == 13149
    assert avp["returned_samples"] == 200


def test_history_endpoint_returns_real_observations_and_validates_dates() -> None:
    client = _real_client()
    resp = client.get("/api/history?city=Delhi&start_date=2024-07-01&end_date=2024-07-10")
    assert resp.status_code == 200
    data = resp.json()
    assert data["city"] == "Delhi"
    assert data["summary"]["record_count"] == 10
    assert len(data["records"]) == 10
    assert data["records"][0]["date"] == "2024-07-01"
    assert data["records"][-1]["date"] == "2024-07-10"

    bad_range = client.get("/api/history?city=Delhi&start_date=2024-07-10&end_date=2024-07-01")
    assert bad_range.status_code == 400

    future_range = client.get("/api/history?city=Delhi&start_date=2026-01-01&end_date=2026-01-10")
    assert future_range.status_code == 400


def test_historical_prediction_valid_and_boundary_rejections() -> None:
    client = _real_client()

    resp = client.post(
        "/api/predict/historical",
        json={"city": "Delhi", "as_of_date": "2024-07-15"},
    )
    assert resp.status_code == 200
    pred = resp.json()
    assert pred["city"] == "Delhi"
    assert pred["as_of_date"] == "2024-07-15"
    assert pred["prediction_date"] == "2024-07-16"
    assert 0.0 <= pred["rain_probability"] <= 1.0
    assert pred["will_rain"] == (pred["rain_probability"] >= 0.55)
    assert pred["predicted_rainfall_mm"] >= 0.0
    assert pred["is_historical_demonstration"] is True
    assert pred["model_info"]["feature_count"] == 69
    assert pred["model_info"]["decision_threshold"] == 0.55
    assert pred["actual_next_day_rainfall_mm"] is not None

    assert (
        client.post(
            "/api/predict/historical",
            json={"city": "Delhi", "as_of_date": "2010-01-05"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/predict/historical",
            json={"city": "Delhi", "as_of_date": "2025-12-31"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/predict/historical",
            json={"city": "Delhi", "as_of_date": "2026-06-01"},
        ).status_code
        == 400
    )
    assert (
        client.post(
            "/api/predict/historical",
            json={"city": "Atlantis", "as_of_date": "2024-07-15"},
        ).status_code
        == 400
    )


def test_missing_model_artifacts_return_honest_503(tmp_path: Path) -> None:
    app = create_app()
    missing_settings = Settings(
        models_dir=tmp_path / "missing_models",
        reports_dir=tmp_path / "missing_reports",
        parquet_dir=tmp_path / "missing_parquet",
    )
    svc = ModelService(settings=missing_settings)
    app.dependency_overrides[get_settings] = lambda: missing_settings
    app.dependency_overrides[get_model_service] = lambda: svc
    client = TestClient(app)

    health = client.get("/api/health").json()
    assert health["status"] == "degraded"
    assert health["models_loaded"] is False

    assert client.get("/api/models").status_code == 503
    assert client.get("/api/models/features").status_code == 503
    assert client.get("/api/models/metrics").status_code == 503
    assert (
        client.post(
            "/api/predict/historical",
            json={"city": "Delhi", "as_of_date": "2024-07-15"},
        ).status_code
        == 503
    )


def _mock_open_meteo_transport(
    *,
    mode: str = "ok",
    start_forecast: date = date(2026, 11, 26),
) -> tuple[httpx.MockTransport, dict[str, int]]:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if mode == "timeout":
            raise httpx.ReadTimeout("Simulated read timeout", request=request)
        if mode == "rate_limit":
            return httpx.Response(
                429,
                headers={"Retry-After": "60"},
                json={"error": True, "reason": "Too many requests"},
            )

        params = dict(request.url.params)
        past_days = int(params.get("past_days", "0") or 0)

        if past_days > 0:
            # Recent observation payload (17 days ending on start_forecast)
            total_days = 17
            obs_start = start_forecast - timedelta(days=total_days - 1)
            times = [(obs_start + timedelta(days=i)).isoformat() for i in range(total_days)]
            daily: dict[str, list[object]] = {"time": times}
            for var in DAILY_VARIABLES:
                if mode == "missing_ml_var" and var == "pressure_msl_mean":
                    continue
                if "temperature" in var or "dew_point" in var:
                    daily[var] = [24.0 + (i % 5) * 0.4 for i in range(total_days)]
                elif "humidity" in var:
                    daily[var] = [62.0 + (i % 6) for i in range(total_days)]
                elif "pressure" in var:
                    daily[var] = [1012.0 - (i % 3) * 0.5 for i in range(total_days)]
                elif "wind_direction" in var:
                    daily[var] = [float((120 + i * 10) % 360) for i in range(total_days)]
                elif "precipitation_hours" in var:
                    daily[var] = [0.0 if i % 4 else 2.0 for i in range(total_days)]
                elif "precipitation_sum" in var or "rain_sum" in var:
                    daily[var] = [0.0 if i % 4 else 3.2 for i in range(total_days)]
                elif "wind_speed" in var:
                    daily[var] = [12.0 + (i % 4) for i in range(total_days)]
                elif "cloud_cover" in var:
                    daily[var] = [30.0 + (i % 5) * 5.0 for i in range(total_days)]
                elif "et0" in var:
                    daily[var] = [3.5 for _ in range(total_days)]
                else:
                    daily[var] = [10.0 for _ in range(total_days)]

            if mode == "null_ml_obs":
                daily["precipitation_sum"][-3] = None

            return httpx.Response(
                200,
                json={"timezone": "Asia/Kolkata", "daily": daily},
            )

        forecast_days = int(params.get("forecast_days", "16") or 16)
        times = [(start_forecast + timedelta(days=i)).isoformat() for i in range(forecast_days)]
        daily_fc: dict[str, list[object]] = {
            "time": times,
            "precipitation_sum": [0.0 if i % 3 else 4.2 for i in range(forecast_days)],
            "precipitation_probability_max": [15 if i % 3 else 75 for i in range(forecast_days)],
            "temperature_2m_max": [29.5 + (i % 3) for i in range(forecast_days)],
            "temperature_2m_min": [16.5 + (i % 2) for i in range(forecast_days)],
            "temperature_2m_mean": [22.8 + (i % 2) * 0.5 for i in range(forecast_days)],
            "wind_speed_10m_max": [14.0 + i * 0.2 for i in range(forecast_days)],
            "relative_humidity_2m_mean": [58 + (i % 5) * 3 for i in range(forecast_days)],
            "weather_code": [1 if i % 3 else 63 for i in range(forecast_days)],
        }
        if mode == "missing_forecast_var":
            del daily_fc["weather_code"]
        return httpx.Response(200, json={"timezone": "Asia/Kolkata", "daily": daily_fc})

    return httpx.MockTransport(handler), calls


def test_forecast_endpoints_return_16_days_cache_and_validate_dates() -> None:
    transport, calls = _mock_open_meteo_transport(mode="ok")
    forecast_svc = ForecastService(cache_ttl_seconds=900.0, transport=transport)
    app = create_app()
    app.dependency_overrides[get_forecast_service] = lambda: forecast_svc
    client = TestClient(app)

    r1 = client.get("/api/forecast/Delhi")
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["city"] == "Delhi"
    assert body1["forecast_days"] == 16
    assert body1["start_date"] == "2026-11-26"
    assert body1["end_date"] == "2026-12-11"
    assert body1["cached"] is False
    assert body1["is_ml_prediction"] is False
    assert len(body1["days"]) == 16
    assert body1["days"][0]["weather_condition"] == "Moderate Rain"
    assert body1["days"][1]["weather_condition"] == "Mainly Clear"
    assert calls["count"] == 1

    # Second call within TTL must hit cache rather than upstream API
    r2 = client.get("/api/forecast/Delhi")
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
    assert calls["count"] == 1

    # Daily lookup within returned dates succeeds; outside dates fails 400
    d_ok = client.get("/api/forecast/Delhi/daily?target_date=2026-11-28")
    assert d_ok.status_code == 200
    assert len(d_ok.json()["days"]) == 1
    assert d_ok.json()["days"][0]["date"] == "2026-11-28"

    d_oob = client.get("/api/forecast/Delhi/daily?target_date=2027-01-15")
    assert d_oob.status_code == 400

    assert client.get("/api/forecast/Atlantis").status_code == 400


def test_forecast_upstream_errors_fail_cleanly() -> None:
    for mode, expected_status in [
        ("timeout", 504),
        ("rate_limit", 429),
        ("missing_forecast_var", 502),
    ]:
        transport, _ = _mock_open_meteo_transport(mode=mode)
        svc = ForecastService(transport=transport)
        app = create_app()
        app.dependency_overrides[get_forecast_service] = lambda s=svc: s
        client = TestClient(app)
        resp = client.get("/api/forecast/Delhi")
        assert resp.status_code == expected_status


def test_live_ml_prediction_runs_real_xgboost_and_rejects_multiday_or_incomplete() -> None:
    transport, _ = _mock_open_meteo_transport(mode="ok")
    svc = ForecastService(transport=transport)
    app = create_app()
    app.dependency_overrides[get_forecast_service] = lambda: svc
    client = TestClient(app)

    resp = client.post("/api/predict/live", json={"city": "Delhi"})
    assert resp.status_code == 200
    pred = resp.json()
    assert pred["city"] == "Delhi"
    assert pred["as_of_date"] == "2026-11-26"
    assert pred["prediction_date"] == "2026-11-27"
    assert pred["is_ml_prediction"] is True
    assert pred["model_info"]["feature_count"] == 69
    assert pred["model_info"]["decision_threshold"] == 0.55
    assert 0.0 <= pred["rain_probability"] <= 1.0
    assert pred["predicted_rainfall_mm"] >= 0.0

    # Reject attempting to force multi-day ML inference (+5 days out)
    bad_target = client.post(
        "/api/predict/live",
        json={"city": "Delhi", "target_date": "2026-12-01"},
    )
    assert bad_target.status_code == 400

    # Missing/null observation variables fail cleanly (502)
    for err_mode in ("missing_ml_var", "null_ml_obs"):
        err_transport, _ = _mock_open_meteo_transport(mode=err_mode)
        err_svc = ForecastService(transport=err_transport)
        app2 = create_app()
        app2.dependency_overrides[get_forecast_service] = lambda s=err_svc: s
        client2 = TestClient(app2)
        err_resp = client2.post("/api/predict/live", json={"city": "Delhi"})
        assert err_resp.status_code == 502
