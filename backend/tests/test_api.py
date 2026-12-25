"""Basic API tests for the RTOShield prototype."""

from __future__ import annotations

import copy

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app, create_app
from app.model_service import ModelService
from app.schemas import ALLOWED_CATEGORIES, PredictionRequest
from preprocessing import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
)

VALID_ORDER = {
    "customer_age": 30,
    "past_purchase_count": 8,
    "past_return_rate": 0.30,
    "product_price": 49.99,
    "discount_percent": 20.0,
    "product_rating": 4.2,
    "session_length_minutes": 60.0,
    "num_product_views": 12,
    "device_type": "mobile",
    "product_category": "clothing",
    "shipping_method": "express",
    "payment_method": "credit_card",
    "used_coupon": 1,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["api"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_file"] == "best_model.joblib"


def test_model_info_lists_features_threshold_and_limitations(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_type"] == "RandomForestClassifier"
    assert body["approved_features"] == FEATURES
    assert len(body["approved_features"]) == 13
    assert body["feature_groups"] == {
        "numeric": NUMERIC_FEATURES,
        "categorical": CATEGORICAL_FEATURES,
        "binary": BINARY_FEATURES,
    }
    assert body["prediction_threshold"] == 0.4
    assert "false positive" in body["threshold_tradeoff"].lower()
    assert "customer" in body["target"]["description"].lower()
    assert body["target"]["positive_class"].startswith("returned = 1")
    limitations = " ".join(body["limitations"]).lower()
    assert "not production-validated" in limitations
    assert "not a cod rto" in limitations
    assert "not verified as a calibrated probability" in body["score_note"].lower()


def test_predict_valid_order(client):
    response = client.post("/predict", json=VALID_ORDER)
    assert response.status_code == 200
    body = response.json()
    assert body["predicted_class"] in (0, 1)
    assert body["predicted_label"] in ("not_returned", "returned")
    assert 0.0 <= body["return_risk_score"] <= 1.0
    assert body["threshold_used"] == 0.4
    expected_class = 1 if body["return_risk_score"] >= 0.4 else 0
    assert body["predicted_class"] == expected_class
    assert (body["predicted_label"] == "returned") == (expected_class == 1)
    assert "not verified as a calibrated probability" in body["score_note"].lower()
    assert "not cod rto" in body["limitation_notice"].lower()


def test_predict_with_higher_threshold_changes_class(client):
    low = client.post("/predict", json=VALID_ORDER, params={"threshold": 0.4})
    high = client.post("/predict", json=VALID_ORDER, params={"threshold": 0.95})
    assert low.status_code == 200 and high.status_code == 200
    assert low.json()["return_risk_score"] == high.json()["return_risk_score"]
    assert high.json()["predicted_class"] == 0
    assert high.json()["threshold_used"] == 0.95


@pytest.mark.parametrize(
    "field,value,expected_fragment",
    [
        ("customer_age", 12, "greater than or equal to 18"),
        ("customer_age", 120, "less than or equal to 100"),
        ("past_purchase_count", 0, "greater than or equal to 1"),
        ("past_return_rate", 1.5, "less than or equal to 1"),
        ("past_return_rate", -0.1, "greater than or equal to 0"),
        ("product_price", -5, "greater than or equal to 0"),
        ("discount_percent", 150, "less than or equal to 100"),
        ("product_rating", 0.5, "greater than or equal to 1"),
        ("product_rating", 6, "less than or equal to 5"),
        ("session_length_minutes", -1, "greater than or equal to 0"),
        ("num_product_views", -1, "greater than or equal to 0"),
        ("used_coupon", 2, "less than or equal to 1"),
        ("device_type", "watch", "Input should be 'desktop', 'mobile' or 'tablet'"),
        ("product_category", "furniture", "Input should be"),
        ("shipping_method", "drone", "Input should be"),
        ("payment_method", "cash", "Input should be"),
        ("customer_age", "thirty", "must be a whole number"),
        ("used_coupon", True, "must be a whole number"),
        ("product_price", "cheap", "must be a number"),
        ("num_product_views", 2.5, "must be a whole number"),
    ],
)
def test_predict_rejects_invalid_values(client, field, value, expected_fragment):
    payload = copy.deepcopy(VALID_ORDER)
    payload[field] = value
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    detail = response.json()["detail"]
    matching = [item for item in detail if item["loc"][-1] == field]
    assert matching, f"No error for field {field}: {detail}"
    assert expected_fragment in matching[0]["msg"]


@pytest.mark.parametrize("missing_field", FEATURES)
def test_predict_rejects_missing_feature(client, missing_field):
    payload = copy.deepcopy(VALID_ORDER)
    del payload[missing_field]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(
        item["loc"][-1] == missing_field and item["type"] == "missing"
        for item in detail
    )


@pytest.mark.parametrize("extra_field", ["order_id", "delivery_delay_days", "foo"])
def test_predict_rejects_extra_fields(client, extra_field):
    payload = copy.deepcopy(VALID_ORDER)
    payload[extra_field] = 1
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert any(item["loc"][-1] == extra_field for item in detail)


@pytest.mark.parametrize("threshold", [0, 0.0, 1, 1.0, -0.2, 1.5])
def test_predict_rejects_bad_threshold(client, threshold):
    response = client.post("/predict", json=VALID_ORDER, params={"threshold": threshold})
    assert response.status_code == 422


def test_predict_rejects_non_object_body(client):
    response = client.post("/predict", json=[VALID_ORDER])
    assert response.status_code == 422


def test_cors_allows_local_frontend(client):
    response = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"

    preflight = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "POST" in preflight.headers.get("access-control-allow-methods", "")


def test_saved_model_loads_and_matches_schema():
    service = ModelService(Settings())
    assert service.load_error is None
    assert service.is_loaded is True
    assert service.model_type == "RandomForestClassifier"
    assert list(service.model.named_steps.keys()) == ["preprocessor", "classifier"]
    assert service.input_features == FEATURES

    preprocessor = service.model.named_steps["preprocessor"]
    expected_columns = [
        col
        for _, transformer, cols in preprocessor.transformers
        if not (isinstance(transformer, str) and transformer == "drop")
        for col in cols
    ]
    assert len(expected_columns) == 13
    assert set(expected_columns) == set(FEATURES)
    assert service.pipeline_columns == expected_columns

    encoder = preprocessor.named_transformers_["categorical"]
    for col, levels in zip(CATEGORICAL_FEATURES, encoder.categories_):
        assert set(levels) == set(ALLOWED_CATEGORIES[col])

    # Schema accepts a valid order and the saved model predicts through the service.
    order = PredictionRequest(**VALID_ORDER)
    result = service.predict(order, threshold=0.4)
    assert result["predicted_class"] in (0, 1)
    assert 0.0 <= result["return_risk_score"] <= 1.0
    assert result["threshold_used"] == 0.4

    # Input column order must not change the score (pipeline selects by name).
    values = order.model_dump()
    import pandas as pd

    reversed_frame = pd.DataFrame(
        [[values[col] for col in reversed(FEATURES)]], columns=list(reversed(FEATURES))
    )
    standard_frame = pd.DataFrame(
        [[values[col] for col in FEATURES]], columns=list(FEATURES)
    )
    assert service.model.predict_proba(reversed_frame)[0][1] == pytest.approx(
        service.model.predict_proba(standard_frame)[0][1]
    )


def test_missing_model_reports_degraded_health_and_503(tmp_path):
    settings = Settings(model_path=tmp_path / "missing.joblib")
    broken = ModelService(settings)
    assert broken.is_loaded is False
    assert broken.load_error is not None

    with TestClient(create_app(broken)) as broken_client:
        health = broken_client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False
        assert broken_client.get("/model-info").status_code == 503
        assert broken_client.post("/predict", json=VALID_ORDER).status_code == 503
