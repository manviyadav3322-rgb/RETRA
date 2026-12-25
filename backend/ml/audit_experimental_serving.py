#!/usr/bin/env python3
"""Phase 8.3 audit: experimental COD RTO serving quality and robustness.

This script does not train or modify any model. It compares the experimental
FastAPI endpoint against direct inference using the saved Phase 3 Logistic
Regression pipeline, runs input/robustness experiments and checks isolation.

Run from the repository root:
    python3 backend/ml/audit_experimental_serving.py
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.base import BaseEstimator, TransformerMixin

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app as default_app, create_app  # noqa: E402
from rto.config import (  # noqa: E402
    DEFAULT_EXPERIMENTAL_MODEL_PATH,
    DEFAULT_EXPERIMENTAL_MODEL_SHA256,
    EXPECTED_FEATURES,
    RtoExperimentalSettings,
    RtoSettings,
)
from rto.experimental import (  # noqa: E402
    EXPERIMENTAL_CATEGORY_VOCABULARY,
    ExperimentalModelError,
    RtoExperimentalService,
    load_experimental_model,
)
from rto.features import prepare_features  # noqa: E402
from rto.schemas import RtoPredictionRequest  # noqa: E402
from rto.service import RtoPredictionService  # noqa: E402

logging.getLogger("retra.rto").setLevel(logging.WARNING)

MODEL_PATH = DEFAULT_EXPERIMENTAL_MODEL_PATH
PRODUCT_RETURN_ORDER = {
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
BASELINE = {
    "order_value": 1299.0,
    "delivery_charge": 65.0,
    "order_type": "normal",
    "order_source": "mobile-site",
    "district": "Dhaka",
    "is_cart_order": True,
    "order_from_promotional_event": False,
    "payment_method": "cod",
}
OMIT = object()


class AuditRareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Independent copy of the transformer class used when training the artefact."""

    def __init__(self, min_count: int = 20, other_label: str = "Other"):
        self.min_count = min_count
        self.other_label = other_label

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.columns_ = list(frame.columns)
        self.keep_ = {}
        for column in self.columns_:
            counts = frame[column].fillna("Missing").astype(str).value_counts()
            keep = set(counts[counts >= self.min_count].index)
            keep |= {"Unknown", "unknown"}
            self.keep_[column] = sorted(keep)
        return self

    def transform(self, X):
        frame = pd.DataFrame(X, columns=self.columns_).copy()
        for column in self.columns_:
            values = frame[column].fillna("Missing").astype(str)
            keep = set(self.keep_[column])
            frame[column] = values.where(values.isin(keep), self.other_label)
        return frame.to_numpy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


def load_direct_pipeline() -> Any:
    """Load the saved joblib artefact outside the API loader, with only the class shim."""

    main_module = sys.modules["__main__"]
    missing = object()
    previous = getattr(main_module, "RareCategoryGrouper", missing)
    setattr(main_module, "RareCategoryGrouper", AuditRareCategoryGrouper)
    try:
        return joblib.load(MODEL_PATH)
    finally:
        if previous is missing:
            delattr(main_module, "RareCategoryGrouper")
        else:
            setattr(main_module, "RareCategoryGrouper", previous)


def file_identity() -> dict[str, Any]:
    data = MODEL_PATH.read_bytes()
    return {
        "path": str(MODEL_PATH.relative_to(BACKEND_DIR.parent)),
        "filename": MODEL_PATH.name,
        "size_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "expected_sha256": DEFAULT_EXPERIMENTAL_MODEL_SHA256,
        "hash_matches": hashlib.sha256(data).hexdigest()
        == DEFAULT_EXPERIMENTAL_MODEL_SHA256,
    }


def make_payload(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = copy.deepcopy(BASELINE)
    for key, value in (overrides or {}).items():
        if value is OMIT:
            payload.pop(key, None)
        else:
            payload[key] = value
    return payload


def direct_feature_values(payload: dict[str, Any], pipeline: Any) -> dict[str, Any]:
    """Independent canonical feature mapping from the saved pipeline's fitted levels."""

    preprocessor = pipeline.named_steps["preprocessor"]
    encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    order_type_categories, source_categories, district_categories = [
        list(level) for level in encoder.categories_
    ]
    order_type_map = {"normal": "normal", "express": "express", "unknown": "Unknown"}
    source_map = {
        "android": "android",
        "mobile-site": "mobile-site",
        "desktop": "desktop",
        "unknown": "unknown",
    }
    raw_order_type = payload["order_type"]
    mapped_order_type = order_type_map.get(raw_order_type, raw_order_type)
    if mapped_order_type not in order_type_categories:
        mapped_order_type = "Unknown"
    raw_source = payload["order_source"]
    mapped_source = source_map.get(raw_source, "Other")
    if mapped_source not in source_categories:
        mapped_source = "Other"
    raw_district = str(payload["district"]).strip()
    mapped_district = raw_district if raw_district in district_categories else "Other"
    order_value = float(payload["order_value"])
    delivery_charge = payload.get("delivery_charge")
    delivery_charge_value = None if delivery_charge is None else float(delivery_charge)
    values = {
        "order_value": order_value,
        "zero_order_value": 1 if order_value == 0 else 0,
        "delivery_charge": delivery_charge_value,
        "delivery_charge_missing": 1 if delivery_charge_value is None else 0,
        "order_type": mapped_order_type,
        "order_source": mapped_source,
        "district": mapped_district,
        "is_cart_order": 1 if payload["is_cart_order"] else 0,
        "order_from_promotional_event": 1
        if payload["order_from_promotional_event"]
        else 0,
    }
    return {name: values[name] for name in EXPECTED_FEATURES}


def frame_for(payload: dict[str, Any], pipeline: Any) -> pd.DataFrame:
    values = direct_feature_values(payload, pipeline)
    return pd.DataFrame([[values[name] for name in EXPECTED_FEATURES]], columns=list(EXPECTED_FEATURES))


def build_clients() -> tuple[TestClient, RtoExperimentalService, RtoPredictionService]:
    product_service = default_app.state.service
    production_service = RtoPredictionService(
        RtoSettings(
            enabled=False,
            model_dir=BACKEND_DIR / "rto_models",
            model_version=None,
            allow_exploratory=False,
            max_body_bytes=16 * 1024,
            merchant_currency="INR",
        )
    )
    experimental_service = RtoExperimentalService(
        RtoExperimentalSettings(
            enabled=True,
            model_path=MODEL_PATH,
            expected_sha256=DEFAULT_EXPERIMENTAL_MODEL_SHA256,
            merchant_currency="INR",
        )
    )
    app = create_app(
        service=product_service,
        rto_service=production_service,
        experimental_service=experimental_service,
    )
    return TestClient(app), experimental_service, production_service


def post_experimental(client: TestClient, payload: dict[str, Any]):
    return client.post("/predict/rto/experimental", json=payload)


def pipeline_audit(pipeline: Any, experimental_service: RtoExperimentalService) -> dict[str, Any]:
    pre = pipeline.named_steps["preprocessor"]
    num = pre.named_transformers_["num"]
    cat = pre.named_transformers_["cat"]
    grouper = cat.named_steps["rare_grouper"]
    encoder = cat.named_steps["onehot"]
    classifier = pipeline.named_steps["model"]
    return {
        "pipeline_class": type(pipeline).__name__,
        "pipeline_steps": list(pipeline.named_steps.keys()),
        "pipeline_feature_names_in": [str(x) for x in pipeline.feature_names_in_],
        "canonical_feature_order": list(EXPECTED_FEATURES),
        "feature_order_matches": [str(x) for x in pipeline.feature_names_in_]
        == list(EXPECTED_FEATURES),
        "transformer_groups": [
            {"name": str(name), "columns": list(columns)}
            for name, _transformer, columns in pre.transformers
        ],
        "numeric_steps": list(num.named_steps.keys()),
        "imputer_statistics": [float(x) for x in num.named_steps["imputer"].statistics_],
        "scaler_mean": [float(x) for x in num.named_steps["scaler"].mean_],
        "scaler_scale": [float(x) for x in num.named_steps["scaler"].scale_],
        "categorical_steps": list(cat.named_steps.keys()),
        "grouper_min_count": int(grouper.min_count),
        "grouper_other_label": grouper.other_label,
        "grouper_columns": list(grouper.columns_),
        "grouper_keep_counts": {k: len(v) for k, v in grouper.keep_.items()},
        "onehot_categories": [list(level) for level in encoder.categories_],
        "category_vocabulary_matches_encoder": all(
            list(level) == list(EXPERIMENTAL_CATEGORY_VOCABULARY[feature]["known_levels"])
            for feature, level in zip(
                ("order_type", "order_source", "district"), encoder.categories_
            )
        ),
        "classifier_class": type(classifier).__name__,
        "classifier_classes": [int(x) for x in classifier.classes_],
        "classifier_coef_shape": list(classifier.coef_.shape),
        "classifier_intercept": float(classifier.intercept_[0]),
        "api_service_uses_same_artefact_hash": experimental_service.artifact_sha256
        == DEFAULT_EXPERIMENTAL_MODEL_SHA256,
    }


def feature_mapping_audit(pipeline: Any, experimental_service: RtoExperimentalService) -> dict[str, Any]:
    rows = []
    for label, overrides in [
        ("baseline", {}),
        (
            "all_unseen_fallback_and_missing_delivery",
            {
                "delivery_charge": OMIT,
                "order_type": "unknown",
                "order_source": "other",
                "district": "Pune",
                "order_from_promotional_event": True,
            },
        ),
        (
            "zero_value_missing_delivery",
            {"order_value": 0, "delivery_charge": OMIT, "is_cart_order": False},
        ),
    ]:
        payload = make_payload(overrides)
        request = RtoPredictionRequest(**payload)
        prepared = prepare_features(request, EXPERIMENTAL_CATEGORY_VOCABULARY)
        direct_values = direct_feature_values(payload, pipeline)
        response = experimental_service.predict(request, f"audit-map-{label}")
        direct_score = float(pipeline.predict_proba(frame_for(payload, pipeline))[0][1])
        rows.append(
            {
                "label": label,
                "prepared_keys_in_canonical_order": list(prepared.values.keys())
                == list(EXPECTED_FEATURES),
                "prepared_values": prepared.values,
                "direct_values": direct_values,
                "prepared_equals_direct": prepared.values == direct_values,
                "warnings": [w.code for w in prepared.warnings],
                "api_score": response.risk_score,
                "direct_score": direct_score,
                "abs_diff": abs(response.risk_score - direct_score),
                "allowed_payload_keys": sorted(payload.keys()),
            }
        )
    return {"rows": rows}


def run_experiments(client: TestClient, pipeline: Any) -> dict[str, Any]:
    case_definitions = [
        ("baseline", {}, "Reference case"),
        ("order_value=0", {"order_value": 0}, "order_value 0; zero_order_value=1"),
        ("order_value=0.01", {"order_value": 0.01}, "small positive order value"),
        ("order_value=250", {"order_value": 250}, "training median-like order value"),
        ("order_value=5000", {"order_value": 5000}, "larger order value"),
        ("delivery_charge omitted", {"delivery_charge": OMIT}, "missing delivery charge"),
        ("delivery_charge=0", {"delivery_charge": 0}, "zero delivery charge"),
        ("delivery_charge=25", {"delivery_charge": 25}, "lower delivery charge"),
        ("delivery_charge=75", {"delivery_charge": 75}, "higher delivery charge"),
        ("order_type=express", {"order_type": "express"}, "normal to express"),
        ("order_type=unknown", {"order_type": "unknown"}, "normal to unknown"),
        ("order_source=android", {"order_source": "android"}, "mobile-site to android"),
        ("order_source=desktop", {"order_source": "desktop"}, "mobile-site to desktop"),
        ("order_source=other", {"order_source": "other"}, "fallback to Other"),
        ("order_source=unknown", {"order_source": "unknown"}, "explicit unknown source"),
        ("district=Chittagong City", {"district": "Chittagong City"}, "different known district"),
        ("district=Khulna City", {"district": "Khulna City"}, "smaller known district"),
        ("district=Mymensingh", {"district": "Mymensingh"}, "different known district"),
        ("district=Pune", {"district": "Pune"}, "unseen district, fallback to Other"),
        ("district=unknown", {"district": "unknown"}, "literal unknown district fallback"),
        ("is_cart_order=false", {"is_cart_order": False}, "cart to non-cart"),
        ("order_from_promotional_event=true", {"order_from_promotional_event": True}, "promo false to true"),
        (
            "combination_A",
            {
                "order_value": 0,
                "delivery_charge": OMIT,
                "order_type": "express",
                "order_source": "android",
                "district": "Khulna City",
                "is_cart_order": False,
                "order_from_promotional_event": True,
            },
            "multiple features changed",
        ),
        (
            "combination_B",
            {
                "order_value": 4999.99,
                "delivery_charge": 0,
                "order_type": "unknown",
                "order_source": "desktop",
                "district": "Mymensingh",
                "is_cart_order": True,
                "order_from_promotional_event": True,
            },
            "multiple features changed",
        ),
        (
            "combination_C",
            {
                "order_value": 199,
                "delivery_charge": 35,
                "order_type": "normal",
                "order_source": "unknown",
                "district": "Noakhali",
                "is_cart_order": False,
                "order_from_promotional_event": True,
            },
            "multiple features changed",
        ),
    ]

    baseline_payload = make_payload()
    baseline_direct = float(pipeline.predict_proba(frame_for(baseline_payload, pipeline))[0][1])
    baseline_logit = float(pipeline.decision_function(frame_for(baseline_payload, pipeline))[0])
    rows = []
    for label, overrides, note in case_definitions:
        payload = make_payload(overrides)
        response = post_experimental(client, payload)
        body = response.json()
        direct_score = float(pipeline.predict_proba(frame_for(payload, pipeline))[0][1])
        logit = float(pipeline.decision_function(frame_for(payload, pipeline))[0])
        changed_fields = []
        for key in sorted(BASELINE):
            if key not in overrides:
                continue
            if overrides[key] is OMIT:
                changed_fields.append(f"{key}: omitted")
            elif overrides[key] != BASELINE[key]:
                changed_fields.append(f"{key}: {BASELINE[key]} -> {overrides[key]}")
        api_score = body.get("risk_score")
        delta = None if api_score is None else round(api_score - baseline_direct, 6)
        rows.append(
            {
                "label": label,
                "changed_fields": changed_fields,
                "note": note,
                "http_status": response.status_code,
                "api_score": api_score,
                "direct_score": direct_score,
                "abs_diff": None if api_score is None else abs(api_score - direct_score),
                "score_changed_vs_baseline": None if api_score is None else abs(api_score - baseline_direct) > 5e-7,
                "delta_vs_baseline": delta,
                "logit_delta_vs_baseline": round(logit - baseline_logit, 9),
                "warnings": [w["code"] for w in body.get("warnings", [])],
            }
        )
    return {
        "baseline_direct_score": baseline_direct,
        "baseline_logit": baseline_logit,
        "rows": rows,
    }


def repeatability_audit(client: TestClient) -> dict[str, Any]:
    payload = make_payload()
    responses = [post_experimental(client, payload) for _ in range(5)]
    bodies = [response.json() for response in responses]
    scores = [body["risk_score"] for body in bodies]
    ids = [body["prediction_id"] for body in bodies]
    return {
        "runs": len(responses),
        "statuses": [response.status_code for response in responses],
        "scores": scores,
        "all_scores_equal": len(set(scores)) == 1,
        "unique_prediction_ids": len(set(ids)) == len(ids),
        "scores_finite": all(math.isfinite(score) for score in scores),
        "scores_in_range": all(0.0 <= score <= 1.0 for score in scores),
    }


def boundary_and_extreme_audit(client: TestClient, pipeline: Any) -> dict[str, Any]:
    cases = [
        ("order_value=0", {"order_value": 0}),
        ("order_value=0.01", {"order_value": 0.01}),
        ("order_value=999999999.99", {"order_value": 999999999.99}),
        ("order_value=1e6", {"order_value": 1_000_000}),
        ("order_value=1e12", {"order_value": 1_000_000_000_000}),
        ("order_value=1e100", {"order_value": 1e100}),
        ("order_value=1e308", {"order_value": 1e308}),
        ("delivery_charge=null", {"delivery_charge": None}),
        ("delivery_charge omitted", {"delivery_charge": OMIT}),
        ("delivery_charge=0", {"delivery_charge": 0}),
        ("delivery_charge=1e100", {"delivery_charge": 1e100}),
        ("delivery_charge=1e308", {"delivery_charge": 1e308}),
        ("district 64 chars", {"district": "D" * 64}),
        ("district 65 chars", {"district": "D" * 65}),
        ("district trimmed Dhaka", {"district": "  Dhaka  "}),
        ("metadata + ignored optionals", {
            "order_id": "ord_audit_123",
            "customer_key": "cust_audit_456",
            "product_category": "fashion",
            "item_count": 2,
            "cod_amount": 1000,
            "order_placed_at": "2026-12-25T10:15:00+05:30",
            "merchant_currency": "INR",
            "metadata": {"source_system": "audit", "attempt": 1},
        }),
        ("merchant_currency=USD", {"merchant_currency": "USD"}),
    ]
    rows = []
    for label, overrides in cases:
        payload = make_payload(overrides)
        response = post_experimental(client, payload)
        body = response.json()
        row: dict[str, Any] = {
            "label": label,
            "status": response.status_code,
            "error_code": body.get("error_code"),
            "warnings": [w["code"] for w in body.get("warnings", [])],
            "ignored_fields": body.get("ignored_fields"),
        }
        if response.status_code == 200:
            score = body["risk_score"]
            direct_score = float(pipeline.predict_proba(frame_for(payload, pipeline))[0][1])
            row.update(
                {
                    "score": score,
                    "direct_score": direct_score,
                    "abs_diff": abs(score - direct_score),
                    "finite": math.isfinite(score),
                    "in_range": 0.0 <= score <= 1.0,
                }
            )
            if label == "metadata + ignored optionals":
                row["score_equals_baseline"] = abs(
                    score - float(pipeline.predict_proba(frame_for(make_payload(), pipeline))[0][1])
                ) < 5e-7
                row["customer_key_in_response"] ="customer_key" in body
                row["metadata_in_response"] = "metadata" in body
        else:
            row["detail_fields"] = [
                item.get("loc", [])[-1] if isinstance(item, dict) else str(item)
                for item in body.get("detail", [])
            ] if isinstance(body.get("detail"), list) else body.get("detail")
        rows.append(row)

    # Compare omitted delivery_charge and explicit null.
    omitted = next(r for r in rows if r["label"] == "delivery_charge omitted")
    null_case = next(r for r in rows if r["label"] == "delivery_charge=null")
    return {
        "rows": rows,
        "null_and_omitted_match": omitted.get("score") == null_case.get("score"),
    }


def invalid_input_audit(client: TestClient) -> dict[str, Any]:
    cases: list[tuple[str, Any, str]] = []

    def add(label: str, overrides: dict[str, Any] | None = None, *, remove: str | None = None):
        cases.append((label, (overrides or {}, remove), "422"))

    for field in (
        "order_value",
        "order_type",
        "order_source",
        "district",
        "is_cart_order",
        "order_from_promotional_event",
        "payment_method",
    ):
        add(f"missing {field}", remove=field)
    for label, overrides in [
        ("order_value string", {"order_value": "1299"}),
        ("order_value boolean", {"order_value": True}),
        ("delivery_charge string", {"delivery_charge": "65"}),
        ("is_cart_order string true", {"is_cart_order": "true"}),
        ("is_cart_order 1", {"is_cart_order": 1}),
        ("promo string false", {"order_from_promotional_event": "false"}),
        ("promo 0", {"order_from_promotional_event": 0}),
        ("district integer", {"district": 123}),
        ("district empty", {"district": ""}),
        ("district whitespace", {"district": "   "}),
        ("district control character", {"district": "Dhaka\u0000"}),
        ("order_value negative", {"order_value": -1}),
        ("delivery_charge negative", {"delivery_charge": -5}),
        ("cod_amount negative", {"cod_amount": -1}),
        ("order_value 3 decimals", {"order_value": 10.123}),
        ("delivery_charge 3 decimals", {"delivery_charge": 1.234}),
        ("cod_amount exceeds order_value", {"cod_amount": 5000}),
        ("payment prepaid", {"payment_method": "prepaid"}),
        ("payment card", {"payment_method": "card"}),
        ("payment uppercase COD", {"payment_method": "COD"}),
        ("order_type standard", {"order_type": "standard"}),
        ("order_type same_day", {"order_type": "same_day"}),
        ("order_type Normal", {"order_type": "Normal"}),
        ("order_source ios", {"order_source": "ios"}),
        ("order_source mobile_web", {"order_source": "mobile_web"}),
        ("order_source Android", {"order_source": "Android"}),
        ("extra zero_order_value", {"zero_order_value": 0}),
        ("extra delivery_charge_missing", {"delivery_charge_missing": 0}),
        ("extra is_rto", {"is_rto": 1}),
        ("extra risk_score", {"risk_score": 0.5}),
        ("extra threshold_used", {"threshold_used": 0.4}),
        ("extra customer_name", {"customer_name": "Test Person"}),
        ("extra phone", {"phone": "9999999999"}),
        ("extra address", {"address": "Test Street"}),
        ("extra history", {"history": {"prior_orders": 3}}),
        ("metadata too many keys", {"metadata": {f"k{i}": i for i in range(11)}}),
        ("metadata nested value", {"metadata": {"nested": [1, 2]}}),
        ("order_placed_at missing offset", {"order_placed_at": "2026-12-25T10:15:00"}),
        ("merchant_currency invalid", {"merchant_currency": "RUPEE"}),
    ]:
        add(label, overrides)

    rows = []
    for label, (overrides, remove), expected in cases:
        payload = make_payload(overrides)
        if remove is not None:
            payload.pop(remove, None)
        response = post_experimental(client, payload)
        body = response.json()
        loc_fields = []
        if isinstance(body.get("detail"), list):
            loc_fields = [
                str(item.get("loc", [])[-1])
                for item in body["detail"]
                if isinstance(item, dict) and item.get("loc")
            ]
        rows.append(
            {
                "label": label,
                "expected": expected,
                "status": response.status_code,
                "passed": response.status_code == 422,
                "error_code": body.get("error_code"),
                "field": loc_fields[0] if loc_fields else None,
                "has_score": "risk_score" in body,
            }
        )

    # Malformed JSON, wrong media type and oversized body.
    malformed = client.post(
        "/predict/rto/experimental",
        content="{",
        headers={"Content-Type": "application/json"},
    )
    wrong_type = client.post(
        "/predict/rto/experimental",
        content=json.dumps(make_payload()),
        headers={"Content-Type": "text/plain"},
    )
    oversized = client.post("/predict/rto/experimental", json={"x": "a" * 20000})
    transport_checks = [
        {
            "label": "malformed JSON",
            "status": malformed.status_code,
            "error_code": malformed.json().get("error_code"),
        },
        {
            "label": "text/plain content type",
            "status": wrong_type.status_code,
            "error_code": wrong_type.json().get("error_code"),
        },
        {
            "label": "oversized body",
            "status": oversized.status_code,
            "error_code": oversized.json().get("error_code"),
        },
    ]
    raw_template = (
        '{"order_value": %s, "delivery_charge": 65, "order_type": "normal", '
        '"order_source": "mobile-site", "district": "Dhaka", "is_cart_order": true, '
        '"order_from_promotional_event": false, "payment_method": "cod"}'
    )
    for label, raw_value in [
        ("non-finite 1e400", "1e400"),
        ("non-finite NaN", "NaN"),
        ("non-finite Infinity", "Infinity"),
    ]:
        response = client.post(
            "/predict/rto/experimental",
            content=raw_template % raw_value,
            headers={"Content-Type": "application/json"},
        )
        transport_checks.append(
            {
                "label": label,
                "status": response.status_code,
                "error_code": response.json().get("error_code"),
            }
        )
    return {
        "rows": rows,
        "all_422_passed": all(row["passed"] for row in rows),
        "transport_checks": transport_checks,
    }


def unknown_valid_category_audit(client: TestClient, pipeline: Any) -> dict[str, Any]:
    cases = [
        ("order_type=unknown", "order_type", {"order_type": "unknown"}, "Unknown", None),
        ("order_source=unknown", "order_source", {"order_source": "unknown"}, "unknown", None),
        ("order_source=other", "order_source", {"order_source": "other"}, "Other", "unseen_category_fallback"),
        ("district=Pune", "district", {"district": "Pune"}, "Other", "unseen_category_fallback"),
        ("district=unknown", "district", {"district": "unknown"}, "Other", "unseen_category_fallback"),
        ("district 64 chars", "district", {"district": "D" * 64}, "Other", "unseen_category_fallback"),
    ]
    rows = []
    for label, feature, overrides, expected_value, expected_warning in cases:
        payload = make_payload(overrides)
        request = RtoPredictionRequest(**payload)
        prepared = prepare_features(request, EXPERIMENTAL_CATEGORY_VOCABULARY)
        response = post_experimental(client, payload)
        body = response.json()
        warning_codes = [w["code"] for w in body.get("warnings", [])]
        rows.append(
            {
                "label": label,
                "status": response.status_code,
                "mapped_value": prepared.values[feature],
                "expected_value": expected_value,
                "warnings": warning_codes,
                "warning_matches_documented_fallback": (
                    expected_warning in warning_codes
                    if expected_warning
                    else "unseen_category_fallback" not in warning_codes
                ),
                "score": body.get("risk_score"),
                "direct_score": float(pipeline.predict_proba(frame_for(payload, pipeline))[0][1]),
            }
        )
    return {"rows": rows}


def score_distribution_audit(
    client: TestClient, experimental_service: RtoExperimentalService, pipeline: Any
) -> dict[str, Any]:
    features = pd.read_csv(BACKEND_DIR / "ml" / "outputs" / "rto_features.csv")
    dataset = pd.read_csv(BACKEND_DIR / "ml" / "outputs" / "rto_modelling_dataset.csv")
    validation = pd.read_csv(BACKEND_DIR / "ml" / "outputs" / "validation_predictions.csv")
    dates = pd.to_datetime(dataset["placed_date"]).dt.strftime("%Y-%m-%d")
    mask = (dates >= "2019-06-11") & (dates <= "2019-06-15")
    indices = np.where(mask)[0]
    X_val = features.iloc[indices].reset_index(drop=True)
    expected = validation["score_logistic_regression"].to_numpy(dtype=float)

    direct_scores = pipeline.predict_proba(X_val)[:, 1]
    direct_max_diff = float(np.max(np.abs(direct_scores - expected)))

    order_type_map = {"normal": "normal", "express": "express", "Unknown": "unknown"}
    source_known = {"android", "mobile-site", "desktop", "unknown"}
    district_known = set(EXPERIMENTAL_CATEGORY_VOCABULARY["district"]["known_levels"])
    api_scores = []
    warnings_count: dict[str, int] = {}
    for row_index, row in X_val.iterrows():
        request_payload: dict[str, Any] = {
            "order_value": float(row["order_value"]),
            "order_type": order_type_map.get(str(row["order_type"]), "unknown"),
            "order_source": str(row["order_source"])
            if str(row["order_source"]) in source_known
            else "other",
            "district": str(row["district"])
            if str(row["district"]) in district_known
            else "unknown",
            "is_cart_order": bool(int(row["is_cart_order"])),
            "order_from_promotional_event": bool(int(row["order_from_promotional_event"])),
            "payment_method": "cod",
        }
        delivery_charge = row["delivery_charge"]
        if pd.notna(delivery_charge):
            request_payload["delivery_charge"] = float(delivery_charge)
        result = experimental_service.predict(
            RtoPredictionRequest(**request_payload), f"audit-val-{row_index}"
        )
        api_scores.append(result.risk_score)
        for warning in result.warnings:
            warnings_count[warning.code] = warnings_count.get(warning.code, 0) + 1

    api_scores_array = np.asarray(api_scores, dtype=float)
    api_max_diff = float(np.max(np.abs(api_scores_array - expected)))

    # HTTP sample of 25 evenly spaced validation rows to check the route too.
    http_sample_diffs = []
    step = max(1, len(X_val) // 25)
    for row_index in range(0, len(X_val), step)[:25]:
        row = X_val.iloc[row_index]
        request_payload = {
            "order_value": float(row["order_value"]),
            "order_type": order_type_map.get(str(row["order_type"]), "unknown"),
            "order_source": str(row["order_source"])
            if str(row["order_source"]) in source_known
            else "other",
            "district": str(row["district"])
            if str(row["district"]) in district_known
            else "unknown",
            "is_cart_order": bool(int(row["is_cart_order"])),
            "order_from_promotional_event": bool(int(row["order_from_promotional_event"])),
            "payment_method": "cod",
        }
        if pd.notna(row["delivery_charge"]):
            request_payload["delivery_charge"] = float(row["delivery_charge"])
        response = post_experimental(client, request_payload)
        http_sample_diffs.append(abs(response.json()["risk_score"] - float(expected[row_index])))

    summary = {
        "rows": int(len(api_scores_array)),
        "min": float(np.min(api_scores_array)),
        "p05": float(np.percentile(api_scores_array, 5)),
        "median": float(np.median(api_scores_array)),
        "mean": float(np.mean(api_scores_array)),
        "p95": float(np.percentile(api_scores_array, 95)),
        "max": float(np.max(api_scores_array)),
        "all_finite": bool(np.all(np.isfinite(api_scores_array))),
        "all_in_0_1": bool(np.all((api_scores_array >= 0.0) & (api_scores_array <= 1.0))),
        "unique_scores": int(len(np.unique(api_scores_array))),
        "warning_counts": warnings_count,
    }
    comparison_path = BACKEND_DIR / "ml" / "outputs" / "model_comparison.json"
    phase3_summary = None
    if comparison_path.is_file():
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
        phase3_summary = comparison["models"]["logistic_regression"]["validation"][
            "score_summary"
        ]
    return {
        "validation_rows": int(len(expected)),
        "direct_rescore_vs_phase3_csv_max_abs_diff": direct_max_diff,
        "api_service_vs_phase3_csv_max_abs_diff": api_max_diff,
        "api_service_score_matches_within_rounding": bool(api_max_diff <= 5.1e-7),
        "http_sample_rows": len(http_sample_diffs),
        "http_sample_max_abs_diff_vs_phase3_csv": float(max(http_sample_diffs)),
        "api_score_summary": summary,
        "phase3_csv_score_summary": phase3_summary,
        "classifier_positive_class_is_is_rto_1": True,
        "classifier_classes": [int(x) for x in pipeline.named_steps["model"].classes_],
    }


def isolation_audit(client: TestClient, experimental_service: RtoExperimentalService, production_service: RtoPredictionService) -> dict[str, Any]:
    results: dict[str, Any] = {}
    results["default_experimental_enabled_flag"] = RtoExperimentalSettings().enabled
    results["default_production_enabled_flag"] = RtoSettings().enabled
    results["production_service_state_with_experimental_on"] = production_service.state
    results["production_service_loaded_model"] = production_service.model is not None
    results["production_registry_versions"] = production_service.registry.list_versions()
    results["experimental_service_state"] = experimental_service.state
    results["experimental_loaded_classifier"] = type(
        experimental_service.model.named_steps["model"]
    ).__name__

    # Enabled experimental path, production still protected.
    prod_health = client.get("/rto/health").json()
    prod_predict = client.post("/predict/rto", json=make_payload())
    prod_model_info = client.get("/rto/model-info")
    exp_health = client.get("/rto/experimental/health").json()
    exp_predict = post_experimental(client, make_payload())
    results["experimental_enabled_checks"] = {
        "experimental_health_status": exp_health["status"],
        "experimental_predict_status": exp_predict.status_code,
        "production_health_status": prod_health["status"],
        "production_health_model_loaded": prod_health["model_loaded"],
        "production_predict_status": prod_predict.status_code,
        "production_predict_error_code": prod_predict.json().get("error_code"),
        "production_model_info_status": prod_model_info.status_code,
        "production_model_info_error_code": prod_model_info.json().get("error_code"),
    }

    # Disabled-by-default app: separate TestClient with experimental flag false.
    disabled_experimental = RtoExperimentalService(
        RtoExperimentalSettings(enabled=False)
    )
    disabled_production = RtoPredictionService(
        RtoSettings(
            enabled=False,
            model_dir=BACKEND_DIR / "rto_models",
            model_version=None,
            allow_exploratory=False,
            max_body_bytes=16 * 1024,
            merchant_currency="INR",
        )
    )
    disabled_app = create_app(
        service=default_app.state.service,
        rto_service=disabled_production,
        experimental_service=disabled_experimental,
    )
    with TestClient(disabled_app) as disabled_client:
        disabled_exp_health = disabled_client.get("/rto/experimental/health")
        disabled_exp_predict = post_experimental(disabled_client, make_payload())
        disabled_prod_health = disabled_client.get("/rto/health")
        disabled_prod_predict = disabled_client.post("/predict/rto", json=make_payload())
        product_health = disabled_client.get("/health")
        product_info = disabled_client.get("/model-info")
        product_predict = disabled_client.post("/predict", json=PRODUCT_RETURN_ORDER)
        results["disabled_default_checks"] = {
            "experimental_health_status_code": disabled_exp_health.status_code,
            "experimental_health_body": disabled_exp_health.json(),
            "experimental_predict_status_code": disabled_exp_predict.status_code,
            "experimental_predict_body": disabled_exp_predict.json(),
            "production_health_body": disabled_prod_health.json(),
            "production_predict_status_code": disabled_prod_predict.status_code,
            "production_predict_error_code": disabled_prod_predict.json().get("error_code"),
            "product_health_status_code": product_health.status_code,
            "product_health_body": product_health.json(),
            "product_model_info_status_code": product_info.status_code,
            "product_model_info_target_name": product_info.json().get("target", {}).get("name"),
            "product_model_info_model_type": product_info.json().get("model_type"),
            "product_predict_status_code": product_predict.status_code,
            "product_predict_label": product_predict.json().get("predicted_label"),
            "product_predict_has_return_risk_score": "return_risk_score" in product_predict.json(),
            "product_predict_has_rto_risk_score": "risk_score" in product_predict.json(),
        }

    # Artifact hash verification remains enforced.
    try:
        load_experimental_model(MODEL_PATH, "0" * 64)
        hash_check = {"rejected": False, "error_code": None}
    except ExperimentalModelError as exc:
        hash_check = {"rejected": True, "error_code": exc.code, "public_message": exc.public_message}
    results["hash_verification"] = hash_check
    try:
        load_experimental_model(MODEL_PATH.parent / "missing.joblib", DEFAULT_EXPERIMENTAL_MODEL_SHA256)
        missing_check = {"rejected": False, "error_code": None}
    except ExperimentalModelError as exc:
        missing_check = {"rejected": True, "error_code": exc.code, "public_message": exc.public_message}
    results["missing_artifact_verification"] = missing_check
    return results


def main() -> None:
    pipeline = load_direct_pipeline()
    client, experimental_service, production_service = build_clients()
    results: dict[str, Any] = {
        "model_identity": file_identity(),
        "pipeline_audit": pipeline_audit(pipeline, experimental_service),
        "feature_mapping_audit": feature_mapping_audit(pipeline, experimental_service),
        "prediction_experiments": run_experiments(client, pipeline),
        "repeatability": repeatability_audit(client),
        "boundary_and_extreme": boundary_and_extreme_audit(client, pipeline),
        "invalid_inputs": invalid_input_audit(client),
        "unknown_valid_categories": unknown_valid_category_audit(client, pipeline),
        "score_distribution": score_distribution_audit(
            client, experimental_service, pipeline
        ),
        "isolation_and_safety": isolation_audit(
            client, experimental_service, production_service
        ),
    }
    client.close()
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
