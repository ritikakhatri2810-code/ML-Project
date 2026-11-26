"""Integration and validation tests for the RainCast AI FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.main import create_app
from backend.services.model_service import ModelService, get_model_service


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
