"""Pydantic request, response and error models for the isolated RTO API.

These models implement contract ``rto-contract-v1`` from
``backend/ml/CANONICAL_FEATURE_SPEC.md`` and ``backend/ml/API_CONTRACT_FINAL.md``.
They are separate from the product-return schemas and must not be merged with
them.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from .config import CONTRACT_VERSION

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_CURRENCY_RE = re.compile(r"^[A-Za-z]{3}$")
_MODEL_STATUS = Literal["exploratory", "candidate", "approved"]


def _reject_control_chars(value: str, field_name: str) -> None:
    if _CONTROL_CHARS.search(value):
        raise ValueError(f"{field_name} must not contain control characters.")


def _validate_amount(value: Any, field_name: str, allow_none: bool) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} must be a number.")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number.")
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite.")
    if Decimal(str(value)).as_tuple().exponent < -2:
        raise ValueError(f"{field_name} must have at most 2 decimal places.")
    return float(value)


def _clean_optional_str(value: Any, field_name: str, max_length: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty when provided.")
    if len(cleaned) > max_length:
        raise ValueError(f"{field_name} must be at most {max_length} characters.")
    _reject_control_chars(cleaned, field_name)
    return cleaned


class RtoPredictionRequest(BaseModel):
    """One COD order at placement. Extra fields are rejected."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "order_value": 1299.0,
                "delivery_charge": 65.0,
                "order_type": "normal",
                "order_source": "mobile-site",
                "district": "Pune",
                "is_cart_order": True,
                "order_from_promotional_event": False,
                "payment_method": "cod",
                "order_id": "ord_7f3a9c",
                "order_placed_at": "2026-12-25T10:15:00+05:30",
                "product_category": "fashion",
                "item_count": 2,
                "merchant_currency": "INR",
            }
        },
    )

    # Required fields
    order_value: float = Field(
        ..., ge=0.0, allow_inf_nan=False, description="Order value (0 or more, at most 2 decimals)."
    )
    order_type: Literal["normal", "express", "unknown"] = Field(
        ..., description="Canonical order type: normal, express or unknown."
    )
    order_source: Literal["android", "mobile-site", "desktop", "other", "unknown"] = Field(
        ..., description="Canonical order source."
    )
    district: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Canonical district name/code, trimmed, or literal unknown.",
    )
    is_cart_order: StrictBool = Field(..., description="True for a cart order.")
    order_from_promotional_event: StrictBool = Field(
        ..., description="True when purchased in a promotional event."
    )
    payment_method: Literal["cod"] = Field(
        ..., description="Only cod is accepted; non-COD orders are out of scope."
    )

    # Optional fields
    delivery_charge: float | None = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Delivery fee; null or missing means imputation + indicator.",
    )
    cod_amount: float | None = Field(
        default=None, ge=0.0, allow_inf_nan=False, description="COD amount, at most order_value."
    )
    order_id: str | None = Field(
        default=None, max_length=128, description="Pseudonymous merchant order reference."
    )
    customer_key: str | None = Field(
        default=None,
        max_length=128,
        description="Pseudonymous merchant-scoped key. Never a feature; not logged raw.",
    )
    product_category: str | None = Field(
        default=None, max_length=64, description="Optional category; ignored by v1 models."
    )
    item_count: int | None = Field(
        default=None, ge=1, le=1000, description="Optional whole item count."
    )
    order_placed_at: datetime | None = Field(
        default=None, description="ISO 8601 timestamp with UTC offset; not more than 5 minutes ahead."
    )
    merchant_currency: str | None = Field(
        default=None, description="ISO 4217 code; must equal configured merchant currency."
    )
    metadata: dict[str, Any] | None = Field(
        default=None, description="Optional non-PII metadata, at most 10 short scalar entries."
    )

    @field_validator("order_value", "delivery_charge", "cod_amount", mode="before")
    @classmethod
    def check_amount(cls, value: Any, info: Any) -> float | None:
        return _validate_amount(value, info.field_name, allow_none=info.field_name != "order_value")

    @field_validator("cod_amount")
    @classmethod
    def check_cod_amount(cls, value: float | None, info: Any) -> float | None:
        if value is None:
            return None
        order_value = info.data.get("order_value")
        if order_value is not None and value > order_value:
            raise ValueError("cod_amount must not exceed order_value.")
        return value

    @field_validator("district", mode="before")
    @classmethod
    def clean_district(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError("district must be a string.")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("district must not be empty.")
        _reject_control_chars(cleaned, "district")
        return cleaned

    @field_validator("order_id", mode="before")
    @classmethod
    def clean_order_id(cls, value: Any) -> str | None:
        return _clean_optional_str(value, "order_id", 128)

    @field_validator("customer_key", mode="before")
    @classmethod
    def clean_customer_key(cls, value: Any) -> str | None:
        return _clean_optional_str(value, "customer_key", 128)

    @field_validator("product_category", mode="before")
    @classmethod
    def clean_product_category(cls, value: Any) -> str | None:
        return _clean_optional_str(value, "product_category", 64)

    @field_validator("item_count", mode="before")
    @classmethod
    def check_item_count(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("item_count must be a whole number.")
        return value

    @field_validator("merchant_currency", mode="before")
    @classmethod
    def clean_merchant_currency(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("merchant_currency must be a string.")
        cleaned = value.strip()
        if not _CURRENCY_RE.fullmatch(cleaned):
            raise ValueError("merchant_currency must be a 3-letter ISO 4217 code.")
        return cleaned.upper()

    @field_validator("order_placed_at", mode="before")
    @classmethod
    def check_timestamp_is_string(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("order_placed_at must be an ISO 8601 timestamp string with an offset.")
        return value

    @field_validator("order_placed_at")
    @classmethod
    def check_timestamp_offset_and_future(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("order_placed_at must include a UTC offset or Z.")
        if value.astimezone(timezone.utc) > datetime.now(timezone.utc) + timedelta(minutes=5):
            raise ValueError("order_placed_at must not be more than 5 minutes in the future.")
        return value

    @field_validator("metadata", mode="before")
    @classmethod
    def check_metadata(cls, value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError("metadata must be an object.")
        if len(value) > 10:
            raise ValueError("metadata must have at most 10 keys.")
        for key, item in value.items():
            if not isinstance(key, str) or not 1 <= len(key) <= 64:
                raise ValueError("metadata keys must be strings of 1 to 64 characters.")
            _reject_control_chars(key, "metadata")
            if item is None or isinstance(item, bool):
                continue
            if isinstance(item, (int, float)):
                if isinstance(item, float) and not math.isfinite(item):
                    raise ValueError("metadata numeric values must be finite.")
                continue
            if isinstance(item, str):
                if len(item) > 128:
                    raise ValueError("metadata text values must be at most 128 characters.")
                _reject_control_chars(item, "metadata")
                continue
            raise ValueError("metadata values must be short text, numbers, booleans or null.")
        return value


class RtoWarning(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    fields: list[str] | None = None


class RtoExplanationReason(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: str
    value: str | int | float | bool | None = None
    direction: Literal["higher_risk", "lower_risk"]
    strength: Literal["low", "medium", "high"]
    detail: str


class RtoExplanation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: str
    explanation_version: str
    top_reasons: list[RtoExplanationReason]


class RtoPredictionResponse(BaseModel):
    """Success response. Never returned while RTO serving is disabled."""

    model_config = ConfigDict(extra="forbid")

    prediction_id: str
    order_id: str | None
    contract_version: str = CONTRACT_VERSION
    model_name: str
    model_version: str
    model_status: _MODEL_STATUS
    target: Literal["cod_rto"] = "cod_rto"
    prediction_timestamp: datetime
    risk_score: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    threshold_used: float = Field(..., gt=0.0, lt=1.0)
    flagged_for_review: bool
    risk_band: Literal["lower", "elevated", "higher"] | None = None
    score_semantics: str
    explanation: RtoExplanation | None = None
    warnings: list[RtoWarning] = Field(default_factory=list)
    ignored_fields: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class RtoTargetDefinitionInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["cod_rto"]
    positive_class: str
    negative_class: str
    description: str
    excluded_or_unresolved: list[str]
    definition_version: str
    reference: str


class RtoModelInfoResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str
    model_version: str
    contract_version: str
    model_status: _MODEL_STATUS
    target: RtoTargetDefinitionInfo
    training_period: dict[str, Any]
    feature_list: list[str]
    input_schema: dict[str, Any]
    category_vocabulary: dict[str, Any]
    threshold_used: float = Field(..., gt=0.0, lt=1.0)
    score_semantics: str
    calibration_status: str
    explanation: dict[str, Any] | None
    evaluation_summary: dict[str, Any]
    limitations: list[str]
    approval: dict[str, Any] | None


class RtoHealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service: Literal["retra-rto"] = "retra-rto"
    status: Literal["ok", "degraded", "disabled"]
    model_loaded: bool
    model_version: str | None
    contract_version: str = CONTRACT_VERSION
    model_status: str | None
    detail: str | None


class RtoExperimentalHealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    service: Literal["retra-rto-experimental"] = "retra-rto-experimental"
    status: Literal["ok", "degraded", "disabled"]
    enabled: bool
    model_loaded: bool
    model_version: str | None
    model_status: Literal["exploratory"] | None
    artifact_filename: str | None
    artifact_sha256: str | None
    experimental_notice: str
    training_note: str
    detail: str | None


class RtoExperimentalPredictionResponse(BaseModel):
    """Success response for the separate experimental historical-isRTO path."""

    model_config = ConfigDict(extra="forbid")

    prediction_id: str
    order_id: str | None
    contract_version: str = CONTRACT_VERSION
    model_name: str
    model_version: str
    model_status: Literal["exploratory"] = "exploratory"
    experimental: Literal[True] = True
    target: Literal["historical_is_rto"] = "historical_is_rto"
    experimental_notice: str
    prediction_timestamp: datetime
    risk_score: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    score_label: Literal["Experimental historical RTO risk score"] = (
        "Experimental historical RTO risk score"
    )
    score_semantics: str
    warnings: list[RtoWarning] = Field(default_factory=list)
    ignored_fields: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ValidationIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    loc: list[str | int]
    msg: str
    type: str


class RtoErrorResponse(BaseModel):
    detail: str | list[ValidationIssue]
    error_code: str
    request_id: str
