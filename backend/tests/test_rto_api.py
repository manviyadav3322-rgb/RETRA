"""Tests for the isolated RTO backend foundation.

No RTO model exists and no predictions are fabricated. Tests cover strict
validation, disabled/unavailable behaviour, model registry guards, privacy-safe
logging and protection of the existing product-return API.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.main import app as default_app, create_app
from app.model_service import ModelService
from app.schemas import PredictionRequest
from rto.config import (
    CONTRACT_VERSION,
    DEFAULT_DISABLED_DETAIL,
    EXPECTED_FEATURES,
    TARGET_NEGATIVE_CLASS,
    TARGET_POSITIVE_CLASS,
    SCORE_SEMANTICS,
    RtoSettings,
)
from rto.features import prepare_features
from rto.model_registry import (
    ModelRegistryError,
    RtoModelMetadata,
    RtoModelRegistry,
    validate_loaded_model,
)
from rto.service import RtoPredictionService, build_model_info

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

VALID_PRODUCT_RETURN_ORDER = {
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

REQUIRED_RTO_FIELDS = [
    "order_value",
    "order_type",
    "order_source",
    "district",
    "is_cart_order",
    "order_from_promotional_event",
    "payment_method",
]

TEST_VOCABULARY = {
    "order_type": {
        "known_levels": ["normal", "express", "Unknown"],
        "value_map": {"normal": "normal", "express": "express", "unknown": "Unknown"},
        "fallback_level": None,
    },
    "order_source": {
        "known_levels": ["android", "mobile-site", "desktop", "unknown", "Other"],
        "value_map": {
            "android": "android",
            "mobile-site": "mobile-site",
            "desktop": "desktop",
            "unknown": "unknown",
        },
        "fallback_level": "Other",
    },
    "district": {
        "known_levels": ["Dhaka", "Khulna City", "Other"],
        "value_map": {},
        "fallback_level": "Other",
    },
}


# Reuse the single product-return service already loaded by the default app so
# RTO tests do not load the large product-return model again for each test.
REAL_PRODUCT_SERVICE = default_app.state.service


def make_app(rto_service: RtoPredictionService):
    return create_app(service=REAL_PRODUCT_SERVICE, rto_service=rto_service)


def make_settings(tmp_path: Path, **overrides) -> RtoSettings:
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


@pytest.fixture
def rto_client(tmp_path):
    service = RtoPredictionService(make_settings(tmp_path))
    with TestClient(make_app(service)) as client:
        yield client


def make_metadata_dict() -> dict:
    return {
        "model_name": "retra-cod-rto",
        "model_version": "rto-cod-v1.0.0",
        "contract_version": CONTRACT_VERSION,
        "model_status": "approved",
        "target": {
            "name": "cod_rto",
            "positive_class": "completed_rto",
            "negative_class": "confirmed_delivery",
            "definition_version": "rto-target-v1",
            "description": "Completed RTO versus confirmed delivery for dispatched COD orders.",
            "excluded_or_unresolved": ["pre_dispatch_cancellations", "unresolved"],
        },
        "training": {
            "market": "IN",
            "currency": "INR",
            "placement_period": "2026-01-01 to 2026-06-30",
            "extracted_at": "2026-09-01T00:00:00Z",
            "maturity_verified": True,
        },
        "feature_list": list(EXPECTED_FEATURES),
        "category_vocabulary": copy.deepcopy(TEST_VOCABULARY),
        "threshold_used": 0.35,
        "score_semantics": SCORE_SEMANTICS,
        "calibration_status": "not_calibrated",
        "explanation": None,
        "evaluation_summary": {"note": "Metadata fixture only; not a real model evaluation."},
        "limitations": ["Outcome maturity verified for fixture only; not a real model."],
        "approval": {
            "approved_by": "test-fixture",
            "approved_at": "2026-09-02T00:00:00Z",
        },
        "artefact": {"filename": "model.joblib", "sha256": "0" * 64},
    }


def write_version(
    tmp_path: Path,
    version: str,
    metadata: dict,
    artefact_bytes: bytes = b"not-a-real-model",
) -> Path:
    version_dir = tmp_path / "rto_models" / version
    version_dir.mkdir(parents=True, exist_ok=True)
    metadata = copy.deepcopy(metadata)
    (version_dir / "model.joblib").write_bytes(artefact_bytes)
    metadata["artefact"]["sha256"] = hashlib.sha256(artefact_bytes).hexdigest()
    (version_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return version_dir


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


def test_valid_rto_request_schema_accepts_canonical_order():
    from rto.schemas import RtoPredictionRequest

    request = RtoPredictionRequest(**VALID_RTO_ORDER)
    assert request.order_value == 1299.0
    assert request.order_type == "normal"
    assert request.order_source == "mobile-site"
    assert request.district == "Pune"
    assert request.is_cart_order is True
    assert request.payment_method == "cod"
    assert request.delivery_charge == 65.0
    assert request.order_id is None
    assert request.customer_key is None


def test_schema_trims_district_and_accepts_optional_fields():
    from rto.schemas import RtoPredictionRequest

    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload.update(
        {
            "district": "  Pune  ",
            "order_id": " ord_1 ",
            "customer_key": " pk_1 ",
            "product_category": "fashion",
            "item_count": 2,
            "cod_amount": 1000.0,
            "order_placed_at": "2026-12-25T10:15:00+05:30",
            "merchant_currency": "inr",
            "metadata": {"source_system": "checkout", "attempt": 1},
        }
    )
    request = RtoPredictionRequest(**payload)
    assert request.district == "Pune"
    assert request.order_id == "ord_1"
    assert request.customer_key == "pk_1"
    assert request.merchant_currency == "INR"


def test_schema_accepts_missing_optional_delivery_charge():
    from rto.schemas import RtoPredictionRequest

    payload = copy.deepcopy(VALID_RTO_ORDER)
    del payload["delivery_charge"]
    request = RtoPredictionRequest(**payload)
    assert request.delivery_charge is None


def test_response_schema_does_not_call_score_a_probability():
    from rto.schemas import RtoPredictionResponse

    assert "probability" not in RtoPredictionResponse.model_fields
    assert "risk_score" in RtoPredictionResponse.model_fields
    assert "not a probability" in SCORE_SEMANTICS.lower()


@pytest.mark.parametrize(
    "field,value",
    [
        ("order_value", -1),
        ("order_value", True),
        ("order_value", "1299"),
        ("order_value", 10.123),
        ("delivery_charge", -5),
        ("delivery_charge", False),
        ("delivery_charge", 10.123),
        ("delivery_charge", "free"),
        ("cod_amount", -1),
        ("cod_amount", 10.999),
        ("cod_amount", 2000.0),  # exceeds order_value
        ("is_cart_order", "true"),
        ("is_cart_order", 1),
        ("order_from_promotional_event", "false"),
        ("order_from_promotional_event", 0),
        ("item_count", 0),
        ("item_count", 1001),
        ("item_count", 2.5),
        ("item_count", True),
        ("product_category", "x" * 65),
        ("order_id", ""),
        ("metadata", {"a": [1, 2]}),
        ("order_placed_at", "2026-12-25T10:15:00"),  # missing offset
    ],
)
def test_invalid_request_inputs_are_rejected(field, value):
    from rto.schemas import RtoPredictionRequest

    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload[field] = value
    with pytest.raises(ValidationError):
        RtoPredictionRequest(**payload)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_numbers_are_rejected(value):
    from rto.schemas import RtoPredictionRequest

    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload["order_value"] = value
    with pytest.raises(ValidationError):
        RtoPredictionRequest(**payload)


def test_future_order_timestamp_is_rejected():
    from datetime import datetime, timedelta, timezone
    from rto.schemas import RtoPredictionRequest

    future = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()
    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload["order_placed_at"] = future
    with pytest.raises(ValidationError):
        RtoPredictionRequest(**payload)


# ---------------------------------------------------------------------------
# API validation and disabled serving
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing_field", REQUIRED_RTO_FIELDS)
def test_predict_rto_rejects_missing_required_field(rto_client, missing_field):
    payload = copy.deepcopy(VALID_RTO_ORDER)
    del payload[missing_field]
    response = rto_client.post("/predict/rto", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["error_code"] == "VALIDATION_ERROR"
    assert body["request_id"]
    assert response.headers["x-request-id"] == body["request_id"]
    assert any(
        issue["loc"][-1] == missing_field and issue["type"] == "missing"
        for issue in body["detail"]
    )


@pytest.mark.parametrize("field", REQUIRED_RTO_FIELDS)
def test_predict_rto_rejects_null_required_field(rto_client, field):
    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload[field] = None
    response = rto_client.post("/predict/rto", json=payload)
    assert response.status_code == 422
    assert response.json()["error_code"] == "VALIDATION_ERROR"


@pytest.mark.parametrize(
    "field,value",
    [
        ("order_value", -10),
        ("order_value", 10.123),
        ("order_value", "1299"),
        ("delivery_charge", -1),
        ("delivery_charge", 1.234),
        ("cod_amount", 5000),
        ("is_cart_order", "yes"),
        ("order_from_promotional_event", 1),
        ("merchant_currency", "USD"),
        ("order_placed_at", "not-a-timestamp"),
        ("metadata", {"too_many": 1, **{f"k{i}": i for i in range(10)}}),
    ],
)
def test_predict_rto_rejects_invalid_values(rto_client, field, value):
    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload[field] = value
    response = rto_client.post("/predict/rto", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["error_code"] == "VALIDATION_ERROR"
    assert body["request_id"]
    assert any(issue["loc"][-1] == field for issue in body["detail"])


def test_predict_rto_rejects_extra_and_derived_fields(rto_client):
    for extra_field, value in [
        ("zero_order_value", 0),
        ("delivery_charge_missing", 0),
        ("is_rto", 1),
        ("risk_score", 0.99),
        ("threshold_used", 0.1),
        ("history", {"prior_orders": 3}),
        ("standard", "normal"),
    ]:
        payload = copy.deepcopy(VALID_RTO_ORDER)
        payload[extra_field] = value
        response = rto_client.post("/predict/rto", json=payload)
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert any(item["loc"][-1] == extra_field for item in detail)


def test_predict_rto_rejects_invalid_payment_method(rto_client):
    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload["payment_method"] = "prepaid"
    response = rto_client.post("/predict/rto", json=payload)
    assert response.status_code == 422
    body = response.json()
    assert body["error_code"] == "VALIDATION_ERROR"
    assert any(
        issue["loc"][-1] == "payment_method" for issue in body["detail"]
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("order_type", "standard"),
        ("order_type", "same_day"),
        ("order_type", "Normal"),
        ("order_source", "ios"),
        ("order_source", "mobile_web"),
        ("order_source", "marketplace"),
        ("order_source", "social"),
        ("order_source", "Android"),
        ("district", ""),
        ("district", "   "),
        ("district", "N" * 65),
        ("district", 123),
    ],
)
def test_predict_rto_rejects_invalid_categories(rto_client, field, value):
    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload[field] = value
    response = rto_client.post("/predict/rto", json=payload)
    assert response.status_code == 422
    assert response.json()["error_code"] == "VALIDATION_ERROR"


@pytest.mark.parametrize(
    "field,value",
    [
        ("district", "Pune"),  # unseen but well-formed
        ("district", "unknown"),
        ("order_source", "other"),
        ("order_source", "unknown"),
        ("order_type", "unknown"),
    ],
)
def test_valid_but_unfamiliar_categories_pass_schema_and_reach_disabled_gate(
    rto_client, field, value
):
    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload[field] = value
    response = rto_client.post("/predict/rto", json=payload)
    # Valid request: passes schema, then hits the disabled serving gate.
    assert response.status_code == 503
    body = response.json()
    assert body["error_code"] == "RTO_DISABLED"
    assert "risk_score" not in body
    assert "flagged_for_review" not in body


def test_missing_optional_values_reach_disabled_gate(rto_client):
    payload = copy.deepcopy(VALID_RTO_ORDER)
    del payload["delivery_charge"]
    response = rto_client.post("/predict/rto", json=payload)
    assert response.status_code == 503
    assert response.json()["error_code"] == "RTO_DISABLED"


def test_predict_rto_returns_503_while_disabled_without_fabricated_score(rto_client):
    response = rto_client.post(
        "/predict/rto", json=VALID_RTO_ORDER, headers={"X-Request-ID": "req-test-1"}
    )
    assert response.status_code == 503
    body = response.json()
    assert set(body.keys()) == {"detail", "error_code", "request_id"}
    assert body["error_code"] == "RTO_DISABLED"
    assert body["detail"] == DEFAULT_DISABLED_DETAIL
    assert body["request_id"] == "req-test-1"
    assert response.headers["x-request-id"] == "req-test-1"
    assert "risk_score" not in body
    assert "prediction_id" not in body


def test_request_id_is_generated_and_invalid_supplied_is_replaced(rto_client):
    first = rto_client.post("/predict/rto", json=VALID_RTO_ORDER)
    assert first.status_code == 503
    assert first.json()["request_id"].startswith("req_")

    invalid = rto_client.post(
        "/predict/rto",
        json=VALID_RTO_ORDER,
        headers={"X-Request-ID": "bad id with spaces"},
    )
    assert invalid.status_code == 503
    generated = invalid.json()["request_id"]
    assert generated.startswith("req_")
    assert generated != "bad id with spaces"


def test_error_framing_for_bad_json_content_type_and_size(tmp_path):
    service = RtoPredictionService(make_settings(tmp_path, max_body_bytes=1024))
    with TestClient(make_app(service)) as client:
        bad_json = client.post(
            "/predict/rto",
            content="{",
            headers={"Content-Type": "application/json"},
        )
        assert bad_json.status_code == 400
        assert bad_json.json()["error_code"] == "MALFORMED_REQUEST"
        assert bad_json.json()["request_id"]

        wrong_type = client.post(
            "/predict/rto",
            content=json.dumps(VALID_RTO_ORDER),
            headers={"Content-Type": "text/plain"},
        )
        assert wrong_type.status_code == 415
        assert wrong_type.json()["error_code"] == "UNSUPPORTED_MEDIA_TYPE"

        oversized = client.post("/predict/rto", json={"x": "a" * 2000})
        assert oversized.status_code == 413
        assert oversized.json()["error_code"] == "REQUEST_TOO_LARGE"


# ---------------------------------------------------------------------------
# Category normalization and fallback preparation
# ---------------------------------------------------------------------------


def test_prepare_features_maps_known_categories_without_warnings():
    from rto.schemas import RtoPredictionRequest

    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload.update(
        {
            "district": "Dhaka",
            "order_type": "express",
            "order_source": "android",
            "delivery_charge": 50.0,
        }
    )
    prepared = prepare_features(RtoPredictionRequest(**payload), TEST_VOCABULARY)
    assert tuple(prepared.values.keys()) == EXPECTED_FEATURES
    assert prepared.values["order_type"] == "express"
    assert prepared.values["order_source"] == "android"
    assert prepared.values["district"] == "Dhaka"
    assert prepared.values["zero_order_value"] == 0
    assert prepared.values["delivery_charge_missing"] == 0
    assert prepared.values["is_cart_order"] == 1
    assert prepared.values["order_from_promotional_event"] == 0
    assert prepared.warnings == []


def test_prepare_features_handles_unknown_explicit_categories():
    from rto.schemas import RtoPredictionRequest

    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload.update(
        {
            "order_type": "unknown",
            "order_source": "unknown",
            "district": "Khulna City",
        }
    )
    prepared = prepare_features(RtoPredictionRequest(**payload), TEST_VOCABULARY)
    assert prepared.values["order_type"] == "Unknown"
    assert prepared.values["order_source"] == "unknown"
    assert prepared.values["district"] == "Khulna City"
    assert prepared.warnings == []


def test_prepare_features_maps_unseen_district_and_other_source_with_warning():
    from rto.schemas import RtoPredictionRequest

    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload.update({"district": "Pune", "order_source": "other"})
    prepared = prepare_features(RtoPredictionRequest(**payload), TEST_VOCABULARY)
    assert prepared.values["district"] == "Other"
    assert prepared.values["order_source"] == "Other"
    codes = [warning.code for warning in prepared.warnings]
    assert codes.count("unseen_category_fallback") == 2
    fields = {
        warning.fields[0]
        for warning in prepared.warnings
        if warning.code == "unseen_category_fallback"
    }
    assert fields == {"district", "order_source"}


def test_prepare_features_missing_delivery_charge_sets_indicator_and_warning():
    from rto.schemas import RtoPredictionRequest

    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload["order_value"] = 0
    payload["delivery_charge"] = None
    payload["customer_key"] = "pk_1"
    payload["product_category"] = "fashion"
    prepared = prepare_features(RtoPredictionRequest(**payload), TEST_VOCABULARY)
    assert prepared.values["zero_order_value"] == 1
    assert prepared.values["delivery_charge"] is None
    assert prepared.values["delivery_charge_missing"] == 1
    warning = [w for w in prepared.warnings if w.code == "delivery_charge_imputed"]
    assert len(warning) == 1
    assert warning[0].fields == ["delivery_charge"]
    assert prepared.ignored_fields == ["product_category", "customer_key"]


def test_prepare_features_unsupported_category_when_no_fallback():
    from rto.exceptions import RtoError
    from rto.schemas import RtoPredictionRequest

    vocabulary = copy.deepcopy(TEST_VOCABULARY)
    vocabulary["district"]["fallback_level"] = None
    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload["district"] = "Pune"
    with pytest.raises(RtoError) as exc_info:
        prepare_features(RtoPredictionRequest(**payload), vocabulary)
    assert exc_info.value.status_code == 422
    assert exc_info.value.error_code == "UNSUPPORTED_CATEGORY"


# ---------------------------------------------------------------------------
# Health, model-info and enabled-but-unavailable behaviour
# ---------------------------------------------------------------------------


def test_rto_health_disabled_and_existing_health_independent(rto_client):
    rto_health = rto_client.get("/rto/health")
    assert rto_health.status_code == 200
    body = rto_health.json()
    assert body == {
        "service": "retra-rto",
        "status": "disabled",
        "model_loaded": False,
        "model_version": None,
        "contract_version": CONTRACT_VERSION,
        "model_status": None,
        "detail": DEFAULT_DISABLED_DETAIL,
    }
    assert "risk_score" not in body

    old_health = rto_client.get("/health")
    assert old_health.status_code == 200
    old_body = old_health.json()
    assert old_body["status"] == "ok"
    assert old_body["model_loaded"] is True
    assert old_body["model_file"] == "best_model.joblib"
    assert "service" not in old_body


def test_default_app_has_rto_disabled_and_existing_routes_present():
    with TestClient(default_app) as client:
        assert client.get("/rto/health").json()["status"] == "disabled"
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/predict/rto", json=VALID_RTO_ORDER).status_code == 503


def test_enabled_without_model_reports_degraded_and_503(tmp_path):
    service = RtoPredictionService(
        make_settings(
            tmp_path,
            enabled=True,
            model_version="rto-cod-v1.0.0",
            model_dir=tmp_path / "missing_models",
        )
    )
    with TestClient(make_app(service)) as client:
        health = client.get("/rto/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "degraded"
        assert body["model_loaded"] is False
        assert body["model_version"] is None
        assert body["detail"] == "RTO model is not configured."
        assert str(tmp_path) not in json.dumps(body)

        predicted = client.post("/predict/rto", json=VALID_RTO_ORDER)
        assert predicted.status_code == 503
        assert predicted.json()["error_code"] == "RTO_MODEL_UNAVAILABLE"
        assert "risk_score" not in predicted.json()

        info = client.get("/rto/model-info")
        assert info.status_code == 503
        assert info.json()["error_code"] == "RTO_MODEL_UNAVAILABLE"

        # Existing product-return routes stay healthy.
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/predict", json=VALID_PRODUCT_RETURN_ORDER).status_code == 200


def test_enabled_without_version_reports_degraded(tmp_path):
    service = RtoPredictionService(make_settings(tmp_path, enabled=True, model_version=None))
    health = service.health_snapshot()
    assert health.status == "degraded"
    assert health.model_loaded is False
    assert health.detail == "RTO model is not configured."


def test_model_info_disabled_returns_503_without_inventing_model(tmp_path):
    service = RtoPredictionService(make_settings(tmp_path))
    with TestClient(make_app(service)) as client:
        response = client.get("/rto/model-info")
        assert response.status_code == 503
        body = response.json()
        assert body["error_code"] == "RTO_DISABLED"
        assert "model_version" not in body
        assert "risk_score" not in body


def test_model_info_builder_uses_validated_metadata():
    metadata = RtoModelMetadata.model_validate(make_metadata_dict())
    info = build_model_info(metadata)
    payload = info.model_dump(mode="json")
    assert payload["model_name"] == "retra-cod-rto"
    assert payload["model_version"] == "rto-cod-v1.0.0"
    assert payload["contract_version"] == "rto-contract-v1"
    assert payload["model_status"] == "approved"
    assert payload["target"]["name"] == "cod_rto"
    assert "completed RTO" in payload["target"]["positive_class"]
    assert "confirmed delivery" in payload["target"]["negative_class"]
    assert payload["target"]["definition_version"] == "rto-target-v1"
    assert payload["feature_list"] == list(EXPECTED_FEATURES)
    assert set(payload["category_vocabulary"]) == {
        "order_type",
        "order_source",
        "district",
    }
    assert payload["threshold_used"] == 0.35
    assert "not a probability" in payload["score_semantics"].lower()
    assert payload["calibration_status"] == "not_calibrated"
    assert payload["limitations"]
    assert payload["approval"]["approved_by"] == "test-fixture"


# ---------------------------------------------------------------------------
# Model registry and isolation
# ---------------------------------------------------------------------------


def test_registry_accepts_valid_metadata_fixture(tmp_path):
    metadata = make_metadata_dict()
    write_version(tmp_path, "rto-cod-v1.0.0", metadata)
    registry = RtoModelRegistry(tmp_path / "rto_models")
    assert registry.list_versions() == ["rto-cod-v1.0.0"]
    registration = registry.validate("rto-cod-v1.0.0")
    assert registration.metadata.model_version == "rto-cod-v1.0.0"
    assert registration.metadata.model_status == "approved"


@pytest.mark.parametrize(
    "mutate,expected_code",
    [
        (lambda m: m["target"].update({"name": "returned", "positive_class": "returned = 1"}), "metadata_invalid"),
        (lambda m: m["target"].update({"positive_class": "initiated_rto"}), "metadata_invalid"),
        (lambda m: m.update({"feature_list": ["customer_age", "past_return_rate"]}), "metadata_invalid"),
        (lambda m: m.update({"contract_version": "rto-contract-v99"}), "metadata_invalid"),
        (lambda m: m.update({"model_name": "product-return-model"}), "metadata_invalid"),
        (lambda m: m["training"].update({"maturity_verified": False}), "metadata_invalid"),
        (lambda m: m.update({"approval": None}), "metadata_invalid"),
        (lambda m: m.update({"threshold_used": 0.5, "score_semantics": "Probability of RTO."}), "metadata_invalid"),
        (lambda m: m["category_vocabulary"].pop("district"), "metadata_invalid"),
        (lambda m: m["category_vocabulary"]["order_type"].update({"value_map": {"standard": "normal"}}), "metadata_invalid"),
        (lambda m: m.update({"unexpected_field": True}), "metadata_invalid"),
    ],
)
def test_registry_rejects_bad_or_product_return_like_metadata(tmp_path, mutate, expected_code):
    metadata = make_metadata_dict()
    mutate(metadata)
    write_version(tmp_path, "rto-cod-v1.0.0", metadata)
    registry = RtoModelRegistry(tmp_path / "rto_models")
    with pytest.raises(ModelRegistryError) as exc_info:
        registry.validate("rto-cod-v1.0.0")
    assert exc_info.value.code == expected_code
    assert str(tmp_path) not in exc_info.value.public_message.lower()


def test_registry_rejects_missing_artifact_and_hash_mismatch(tmp_path):
    metadata = make_metadata_dict()
    version_dir = write_version(tmp_path, "rto-cod-v1.0.0", metadata)
    registry = RtoModelRegistry(tmp_path / "rto_models")

    (version_dir / "model.joblib").unlink()
    with pytest.raises(ModelRegistryError) as exc_info:
        registry.validate("rto-cod-v1.0.0")
    assert exc_info.value.code == "artifact_missing"

    (version_dir / "model.joblib").write_bytes(b"tampered-bytes")
    with pytest.raises(ModelRegistryError) as exc_info:
        registry.validate("rto-cod-v1.0.0")
    assert exc_info.value.code == "artifact_integrity_failed"


def test_registry_rejects_unsafe_versions_and_missing_directory(tmp_path):
    registry = RtoModelRegistry(tmp_path / "missing")
    with pytest.raises(ModelRegistryError) as exc_info:
        registry.validate("rto-cod-v1.0.0")
    assert exc_info.value.code == "model_not_configured"
    assert registry.list_versions() == []

    for version in ("../models", "a/b", "", None):
        with pytest.raises(ModelRegistryError) as exc_info:
            registry.validate(version)
        assert exc_info.value.code == "model_not_configured"


def test_exploratory_model_is_not_served_without_explicit_internal_flag(tmp_path):
    metadata = make_metadata_dict()
    metadata.update(
        {
            "model_version": "rto-cod-v0.1.0",
            "model_status": "exploratory",
            "approval": None,
            "training": {
                "market": "BD",
                "currency": "BDT",
                "placement_period": "June 2019",
                "extracted_at": "2019-06-30T00:00:00Z",
                "maturity_verified": False,
            },
        }
    )
    write_version(tmp_path, "rto-cod-v0.1.0", metadata)
    service = RtoPredictionService(
        make_settings(
            tmp_path,
            enabled=True,
            model_version="rto-cod-v0.1.0",
            allow_exploratory=False,
        )
    )
    health = service.health_snapshot()
    assert health.status == "degraded"
    assert health.model_loaded is False
    assert health.model_status == "exploratory"
    assert health.detail == "RTO model is not approved for serving."


def test_approved_metadata_with_invalid_artifact_reports_degraded_not_serving(tmp_path):
    metadata = make_metadata_dict()
    write_version(tmp_path, "rto-cod-v1.0.0", metadata, artefact_bytes=b"not-a-real-model")
    service = RtoPredictionService(
        make_settings(tmp_path, enabled=True, model_version="rto-cod-v1.0.0")
    )
    health = service.health_snapshot()
    assert health.status == "degraded"
    assert health.model_loaded is False
    assert health.model_version is None
    assert health.detail == "RTO model failed to load."


def test_product_return_pipeline_is_rejected_by_rto_model_validator():
    product_model_path = Path(__file__).resolve().parents[1] / "models" / "best_model.joblib"
    product_model = joblib.load(product_model_path)
    with pytest.raises(ModelRegistryError) as exc_info:
        validate_loaded_model(product_model)
    assert exc_info.value.code == "model_interface_invalid"


def test_registry_does_not_accept_product_return_metadata_file(tmp_path):
    backend_dir = Path(__file__).resolve().parents[1]
    version_dir = tmp_path / "rto_models" / "v1"
    version_dir.mkdir(parents=True)
    (version_dir / "metadata.json").write_text(
        (backend_dir / "models" / "model_metadata.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (version_dir / "best_model.joblib").write_bytes(
        (backend_dir / "models" / "best_model.joblib").read_bytes()
    )
    registry = RtoModelRegistry(tmp_path / "rto_models")
    with pytest.raises(ModelRegistryError) as exc_info:
        registry.validate("v1")
    assert exc_info.value.code == "metadata_invalid"


# ---------------------------------------------------------------------------
# No fallback and old/new route separation
# ---------------------------------------------------------------------------


def test_old_predict_does_not_route_through_rto_service(tmp_path, monkeypatch):
    rto_service = RtoPredictionService(make_settings(tmp_path))

    def fail_if_called(*args, **kwargs):
        raise AssertionError("RTO service must not be called by /predict")

    monkeypatch.setattr(rto_service, "predict", fail_if_called)
    monkeypatch.setattr(rto_service, "health_snapshot", fail_if_called)
    with TestClient(make_app(rto_service)) as client:
        response = client.post("/predict", json=VALID_PRODUCT_RETURN_ORDER)
        assert response.status_code == 200
        body = response.json()
        assert body["predicted_label"] in ("not_returned", "returned")
        assert "return_risk_score" in body
        assert "model_version" not in body
        assert "flagged_for_review" not in body


def test_rto_predict_does_not_call_product_return_service(tmp_path, monkeypatch):
    rto_service = RtoPredictionService(make_settings(tmp_path))
    app = make_app(rto_service)
    product_service = app.state.service

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Product-return service must not be called by /predict/rto")

    monkeypatch.setattr(product_service, "predict", fail_if_called)
    with TestClient(app) as client:
        response = client.post("/predict/rto", json=VALID_RTO_ORDER)
        assert response.status_code == 503
        assert response.json()["error_code"] == "RTO_DISABLED"
        assert "return_risk_score" not in response.json()
        assert "risk_score" not in response.json()
        assert "prediction_id" not in response.json()

        # Product-return service still works for its own route when not patched.
        assert client.get("/health").json()["model_loaded"] is True


def test_rto_route_rejects_product_return_payload_and_old_route_rejects_rto_payload(
    rto_client,
):
    rto_response = rto_client.post("/predict/rto", json=VALID_PRODUCT_RETURN_ORDER)
    assert rto_response.status_code == 422
    assert rto_response.json()["error_code"] == "VALIDATION_ERROR"
    assert "return_risk_score" not in rto_response.json()

    old_response = rto_client.post("/predict", json=VALID_RTO_ORDER)
    assert old_response.status_code == 422
    assert "error_code" not in old_response.json()  # old route keeps FastAPI default shape


def test_product_return_routes_unchanged_in_combined_app(rto_client):
    health = rto_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["model_file"] == "best_model.joblib"

    info = rto_client.get("/model-info")
    assert info.status_code == 200
    info_body = info.json()
    assert info_body["approved_features"] == PredictionRequest.model_fields.keys() or len(
        info_body["approved_features"]
    ) == 13
    assert info_body["target"]["name"] == "returned"

    prediction = rto_client.post("/predict", json=VALID_PRODUCT_RETURN_ORDER)
    assert prediction.status_code == 200
    body = prediction.json()
    assert body["predicted_label"] in ("not_returned", "returned")
    assert "return_risk_score" in body
    assert "score_note" in body


# ---------------------------------------------------------------------------
# Logging and privacy
# ---------------------------------------------------------------------------


def test_prediction_rejection_logs_no_personal_data(rto_client, caplog):
    payload = copy.deepcopy(VALID_RTO_ORDER)
    payload.update(
        {
            "order_id": "ORDER_SECRET_999",
            "customer_key": "CUSTOMER_SECRET_123",
            "district": "Pune",
            "metadata": {"phone": "9999999999", "note": "ADDRESS_SECRET_LANE"},
        }
    )
    with caplog.at_level(logging.INFO, logger="retra"):
        response = rto_client.post(
            "/predict/rto",
            json=payload,
            headers={"X-Request-ID": "req-privacy-test"},
        )
    assert response.status_code == 503
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert "req-privacy-test" in logged
    assert "RTO_DISABLED" in logged
    for secret in (
        "ORDER_SECRET_999",
        "CUSTOMER_SECRET_123",
        "9999999999",
        "ADDRESS_SECRET_LANE",
        "Pune",
        "1299",
    ):
        assert secret not in logged
