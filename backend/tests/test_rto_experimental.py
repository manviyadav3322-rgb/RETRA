"""Tests for the separate opt-in experimental historical-isRTO serving path."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app as default_app, create_app
from rto.config import (
    CONTRACT_VERSION,
    DEFAULT_EXPERIMENTAL_MODEL_PATH,
    DEFAULT_EXPERIMENTAL_MODEL_SHA256,
    EXPECTED_FEATURES,
    EXPERIMENTAL_MODEL_VERSION,
    RtoExperimentalSettings,
    RtoSettings,
)
from rto.experimental import (
    EXPERIMENTAL_CATEGORY_VOCABULARY,
    EXPERIMENTAL_NOTICE,
    EXPERIMENTAL_SCORE_LABEL,
    RtoExperimentalService,
    load_experimental_model,
    validate_experimental_model,
)
from rto.features import prepare_features
from rto.schemas import RtoPredictionRequest
from rto.service import RtoPredictionService

VALID_RTO_ORDER = {
    "order_value": 1299.0,
    "delivery_charge": 65.0,
    "order_type": "normal",
    "order_source": "mobile-site",
    "district": "Pune",
    "is_cart_order": True,
    "order_from_promotional_event": False,
    "payment_method": "cod",
}

REAL_PRODUCT_SERVICE = default_app.state.service


def make_app(rto_service: RtoPredictionService, experimental_service: RtoExperimentalService):
    return create_app(
        service=REAL_PRODUCT_SERVICE,
        rto_service=rto_service,
        experimental_service=experimental_service,
    )


def production_settings(tmp_path: Path, **overrides) -> RtoSettings:
    params = {
        "enabled": False,
        "model_dir": tmp_path / "rto_models",
        "model_version": None,
        "allow_exploratory": False,
        "max_body_bytes": 16 * 1024,
        "merchant_currency": "INR",
    }
    params.update(overrides)
    return RtoSettings(**params)


def experimental_settings(**overrides) -> RtoExperimentalSettings:
    params = {
        "enabled": True,
        "model_path": DEFAULT_EXPERIMENTAL_MODEL_PATH,
        "expected_sha256": DEFAULT_EXPERIMENTAL_MODEL_SHA256,
        "merchant_currency": "INR",
    }
    params.update(overrides)
    return RtoExperimentalSettings(**params)


@pytest.fixture
def experimental_client(tmp_path):
    production = RtoPredictionService(production_settings(tmp_path))
    experimental = RtoExperimentalService(experimental_settings())
    with TestClient(make_app(production, experimental)) as client:
        yield client


def test_experimental_mode_is_disabled_by_default(tmp_path):
    settings = RtoExperimentalSettings()
    # The process environment does not enable experimental mode in tests.
    assert settings.enabled is False
    service = RtoExperimentalService(RtoExperimentalSettings(enabled=False))
    health = service.health_snapshot()
    assert health.status == "disabled"
    assert health.enabled is False
    assert health.model_loaded is False
    assert health.model_version is None
    assert health.artifact_sha256 is None

    production = RtoPredictionService(production_settings(tmp_path))
    with TestClient(make_app(production, service)) as client:
        response = client.get("/rto/experimental/health")
        assert response.status_code == 200
        body = response.json()
        assert body["service"] == "retra-rto-experimental"
        assert body["status"] == "disabled"
        assert body["enabled"] is False
        assert body["model_loaded"] is False
        assert body["experimental_notice"] == EXPERIMENTAL_NOTICE

        predicted = client.post("/predict/rto/experimental", json=VALID_RTO_ORDER)
        assert predicted.status_code == 503
        assert predicted.json()["error_code"] == "RTO_EXPERIMENTAL_DISABLED"
        assert "risk_score" not in predicted.json()

        # Existing production RTO route stays independently disabled.
        assert client.post("/predict/rto", json=VALID_RTO_ORDER).json()["error_code"] == "RTO_DISABLED"


def test_enabled_experimental_health_reports_real_artifact_identity(experimental_client):
    response = experimental_client.get("/rto/experimental/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["enabled"] is True
    assert body["model_loaded"] is True
    assert body["model_version"] == EXPERIMENTAL_MODEL_VERSION
    assert body["model_status"] == "exploratory"
    assert body["artifact_filename"] == "logistic_regression.joblib"
    assert body["artifact_sha256"] == DEFAULT_EXPERIMENTAL_MODEL_SHA256
    assert body["experimental_notice"] == EXPERIMENTAL_NOTICE
    assert "historical isRTO" in body["training_note"]
    assert "not a calibrated probability" in body["training_note"]
    assert body["detail"] is None
    assert str(DEFAULT_EXPERIMENTAL_MODEL_PATH.parent) not in json.dumps(body)


def test_enabled_experimental_prediction_uses_saved_pipeline(experimental_client):
    response = experimental_client.post(
        "/predict/rto/experimental",
        json=VALID_RTO_ORDER,
        headers={"X-Request-ID": "req-exp-1"},
    )
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "req-exp-1"
    body = response.json()
    assert body["model_name"] == "retra-cod-rto"
    assert body["model_version"] == EXPERIMENTAL_MODEL_VERSION
    assert body["model_status"] == "exploratory"
    assert body["experimental"] is True
    assert body["target"] == "historical_is_rto"
    assert body["experimental_notice"] == EXPERIMENTAL_NOTICE
    assert body["score_label"] == EXPERIMENTAL_SCORE_LABEL
    assert body["contract_version"] == CONTRACT_VERSION
    assert body["prediction_id"]
    assert 0.0 <= body["risk_score"] <= 1.0
    assert "not a calibrated probability" in body["score_semantics"].lower()
    assert "not trained on indian merchant data" in body["score_semantics"].lower()
    assert any("experimental" in item.lower() for item in body["limitations"])
    assert any("historical isrto" in item.lower() for item in body["limitations"])
    assert body["warnings"]
    # No production-only operational fields or fabricated metrics.
    for forbidden in (
        "flagged_for_review",
        "threshold_used",
        "risk_band",
        "confidence",
        "accuracy",
        "expected_loss",
    ):
        assert forbidden not in body

    # Compare against the saved pipeline scored directly with canonical feature prep.
    model, _ = load_experimental_model(
        DEFAULT_EXPERIMENTAL_MODEL_PATH, DEFAULT_EXPERIMENTAL_MODEL_SHA256
    )
    prepared = prepare_features(
        RtoPredictionRequest(**VALID_RTO_ORDER), EXPERIMENTAL_CATEGORY_VOCABULARY
    )
    frame = pd.DataFrame(
        [[prepared.values[name] for name in EXPECTED_FEATURES]],
        columns=list(EXPECTED_FEATURES),
    )
    expected = float(model.predict_proba(frame)[0][1])
    assert body["risk_score"] == round(expected, 6)


def test_real_saved_pipeline_score_matches_phase3_validation_prediction(experimental_client):
    # Known request scored with the saved artifact: earlier verification gave 0.4367324625...
    payload = {
        "order_value": 1299.0,
        "delivery_charge": 65.0,
        "order_type": "normal",
        "order_source": "mobile-site",
        "district": "Dhaka",
        "is_cart_order": True,
        "order_from_promotional_event": False,
        "payment_method": "cod",
    }
    response = experimental_client.post("/predict/rto/experimental", json=payload)
    assert response.status_code == 200
    assert response.json()["risk_score"] == 0.436732
    assert response.json()["warnings"] == []


def test_feature_order_and_preprocessing_match_saved_pipeline(experimental_client):
    model, _ = load_experimental_model(
        DEFAULT_EXPERIMENTAL_MODEL_PATH, DEFAULT_EXPERIMENTAL_MODEL_SHA256
    )

    # The pipeline is fitted with the canonical nine names in canonical order.
    assert list(model.feature_names_in_) == list(EXPECTED_FEATURES)
    prepared = prepare_features(
        RtoPredictionRequest(**VALID_RTO_ORDER), EXPERIMENTAL_CATEGORY_VOCABULARY
    )
    canonical = pd.DataFrame(
        [[prepared.values[name] for name in EXPECTED_FEATURES]],
        columns=list(EXPECTED_FEATURES),
    )
    reordered = canonical[list(reversed(list(EXPECTED_FEATURES)))]
    score = float(model.predict_proba(canonical)[0][1])
    score_reordered = float(model.predict_proba(reordered)[0][1])
    assert score == pytest.approx(score_reordered, abs=1e-12)

    # Missing delivery_charge is imputed inside the saved pipeline and flagged.
    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload.pop("delivery_charge")
    response = experimental_client.post("/predict/rto/experimental", json=payload)
    assert response.status_code == 200
    body = response.json()
    codes = [warning["code"] for warning in body["warnings"]]
    assert "delivery_charge_imputed" in codes
    missing_prepared = prepare_features(
        RtoPredictionRequest(**payload), EXPERIMENTAL_CATEGORY_VOCABULARY
    )
    missing_frame = pd.DataFrame(
        [[missing_prepared.values[name] for name in EXPECTED_FEATURES]],
        columns=list(EXPECTED_FEATURES),
    )
    assert body["risk_score"] == round(float(model.predict_proba(missing_frame)[0][1]), 6)


def test_experimental_loader_rejects_product_return_model():
    product_model_path = Path(__file__).resolve().parents[1] / "models" / "best_model.joblib"
    product_model = joblib.load(product_model_path)
    with pytest.raises(Exception) as exc_info:
        validate_experimental_model(product_model)
    assert "validation" in str(exc_info.value).lower()


def test_missing_artifact_reports_degraded_and_never_fabricates(tmp_path):
    production = RtoPredictionService(production_settings(tmp_path))
    service = RtoExperimentalService(
        experimental_settings(model_path=tmp_path / "missing.joblib")
    )
    health = service.health_snapshot()
    assert health.status == "degraded"
    assert health.enabled is True
    assert health.model_loaded is False
    assert health.detail == "Experimental RTO model artefact is not available."
    assert service.load_error_code == "artifact_missing"
    assert str(tmp_path) not in (health.detail or "")

    with TestClient(make_app(production, service)) as client:
        response = client.post("/predict/rto/experimental", json=VALID_RTO_ORDER)
        assert response.status_code == 503
        body = response.json()
        assert body["error_code"] == "RTO_EXPERIMENTAL_MODEL_UNAVAILABLE"
        assert "risk_score" not in body
        # Production route is unaffected and still disabled.
        assert client.post("/predict/rto", json=VALID_RTO_ORDER).status_code == 503


def test_integrity_mismatch_and_invalid_artifact_fail_closed(tmp_path):
    production = RtoPredictionService(production_settings(tmp_path))
    mismatch = RtoExperimentalService(
        experimental_settings(expected_sha256="0" * 64)
    )
    assert mismatch.state == "degraded"
    assert mismatch.load_error_code == "artifact_integrity_failed"
    with TestClient(make_app(production, mismatch)) as client:
        assert client.post("/predict/rto/experimental", json=VALID_RTO_ORDER).status_code == 503
        assert (
            client.get("/rto/experimental/health").json()["detail"]
            == "Experimental RTO model artefact failed integrity validation."
        )

    bad_bytes = b"not-a-joblib-model"
    bad_path = tmp_path / "bad.joblib"
    bad_path.write_bytes(bad_bytes)
    bad_hash = hashlib.sha256(bad_bytes).hexdigest()
    invalid = RtoExperimentalService(
        experimental_settings(model_path=bad_path, expected_sha256=bad_hash)
    )
    assert invalid.state == "degraded"
    assert invalid.load_error_code == "model_load_failed"
    health = invalid.health_snapshot()
    assert health.model_loaded is False
    assert health.model_version is None
    assert health.detail == "Experimental RTO model failed to load."


@pytest.mark.parametrize(
    "field,value",
    [
        ("order_value", -1),
        ("order_value", 10.123),
        ("order_type", "standard"),
        ("order_source", "ios"),
        ("payment_method", "prepaid"),
        ("district", ""),
        ("zero_order_value", 1),
        ("is_rto", 0),
        ("is_cart_order", "true"),
    ],
)
def test_experimental_endpoint_rejects_invalid_inputs_with_422(
    experimental_client, field, value
):
    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload[field] = value
    response = experimental_client.post("/predict/rto/experimental", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["error_code"] == "VALIDATION_ERROR"
    assert body["request_id"]
    assert "risk_score" not in body


def test_experimental_endpoint_rejects_missing_required_field(experimental_client):
    payload = copy.deepcopy(VALID_RTO_ORDER)
    del payload["order_value"]
    response = experimental_client.post("/predict/rto/experimental", json=payload)
    assert response.status_code == 422
    assert any(
        issue["loc"][-1] == "order_value" and issue["type"] == "missing"
        for issue in response.json()["detail"]
    )


def test_experimental_route_never_calls_product_return_or_production_rto_service(
    tmp_path, monkeypatch
):
    production = RtoPredictionService(production_settings(tmp_path))
    experimental = RtoExperimentalService(experimental_settings())
    app = make_app(production, experimental)
    product_service = app.state.service

    def fail_product(*args, **kwargs):
        raise AssertionError("Product-return model must never be called for experimental RTO")

    def fail_production(*args, **kwargs):
        raise AssertionError("Production RTO service must never be called for experimental RTO")

    monkeypatch.setattr(product_service, "predict", fail_product)
    monkeypatch.setattr(production, "predict", fail_production)

    with TestClient(app) as client:
        response = client.post("/predict/rto/experimental", json=VALID_RTO_ORDER)
        assert response.status_code == 200
        assert response.json()["target"] == "historical_is_rto"
        assert "return_risk_score" not in response.json()

        # Production RTO route stays in its own disabled state, independent of experimental.
        prod_health = client.get("/rto/health")
        assert prod_health.status_code == 200
        assert prod_health.json()["status"] == "disabled"


def test_production_rto_endpoint_remains_independently_protected(experimental_client):
    health = experimental_client.get("/rto/health")
    assert health.status_code == 200
    assert health.json()["status"] == "disabled"
    assert health.json()["model_loaded"] is False

    production_predict = experimental_client.post("/predict/rto", json=VALID_RTO_ORDER)
    assert production_predict.status_code == 503
    assert production_predict.json()["error_code"] == "RTO_DISABLED"
    assert "risk_score" not in production_predict.json()

    model_info = experimental_client.get("/rto/model-info")
    assert model_info.status_code == 503
    assert model_info.json()["error_code"] == "RTO_DISABLED"

    # Existing product-return API still works.
    product_payload = {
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
    assert experimental_client.post("/predict", json=product_payload).status_code == 200
