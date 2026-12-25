"""Request and response models for the RTOShield prototype API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Allowed category levels. These match the levels seen in train.csv and are
# checked against the saved OneHotEncoder when the model loads.
ALLOWED_CATEGORIES: dict[str, tuple[str, ...]] = {
    "device_type": ("desktop", "mobile", "tablet"),
    "product_category": (
        "beauty",
        "clothing",
        "electronics",
        "home",
        "sports",
        "toys",
    ),
    "shipping_method": ("express", "same_day", "standard"),
    "payment_method": ("apple_pay", "credit_card", "debit_card", "paypal"),
}


def _check_number(value, field_name: str):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number.")
    return value


class PredictionRequest(BaseModel):
    """One order. All 13 approved features are required. Extra fields are rejected."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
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
        },
    )

    customer_age: int = Field(
        ..., ge=18, le=100, description="Customer age in years (18 to 100)."
    )
    past_purchase_count: int = Field(
        ..., ge=1, description="Number of past purchases (at least 1)."
    )
    past_return_rate: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Share of past orders returned, from 0 to 1.",
    )
    product_price: float = Field(
        ..., ge=0.0, allow_inf_nan=False, description="Product price (0 or more)."
    )
    discount_percent: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        allow_inf_nan=False,
        description="Discount percent (0 to 100).",
    )
    product_rating: float = Field(
        ...,
        ge=1.0,
        le=5.0,
        allow_inf_nan=False,
        description="Product rating (1 to 5).",
    )
    session_length_minutes: float = Field(
        ...,
        ge=0.0,
        allow_inf_nan=False,
        description="Session length in minutes (0 or more).",
    )
    num_product_views: int = Field(
        ..., ge=0, description="Number of products viewed (0 or more)."
    )
    device_type: Literal["desktop", "mobile", "tablet"] = Field(
        ..., description="Device used for the order."
    )
    product_category: Literal[
        "beauty", "clothing", "electronics", "home", "sports", "toys"
    ] = Field(..., description="Product category.")
    shipping_method: Literal["express", "same_day", "standard"] = Field(
        ..., description="Shipping method."
    )
    payment_method: Literal["apple_pay", "credit_card", "debit_card", "paypal"] = (
        Field(..., description="Payment method.")
    )
    used_coupon: int = Field(
        ..., ge=0, le=1, description="1 if a coupon was used, else 0."
    )

    @field_validator(
        "customer_age",
        "past_purchase_count",
        "num_product_views",
        "used_coupon",
        mode="before",
    )
    @classmethod
    def check_whole_number(cls, value, info):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{info.field_name} must be a whole number.")
        return value

    @field_validator(
        "past_return_rate",
        "product_price",
        "discount_percent",
        "product_rating",
        "session_length_minutes",
        mode="before",
    )
    @classmethod
    def check_float(cls, value, info):
        return _check_number(value, info.field_name)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    api: str
    model_loaded: bool
    model_file: str
    detail: str | None = None


class FeatureGroups(BaseModel):
    numeric: list[str]
    categorical: list[str]
    binary: list[str]


class TargetDefinition(BaseModel):
    name: str
    positive_class: str
    description: str


class ModelInfoResponse(BaseModel):
    model_type: str
    model_artifact: str
    model_fit: str
    pipeline_steps: list[str]
    approved_features: list[str]
    feature_groups: FeatureGroups
    excluded_features: dict[str, str]
    target: TargetDefinition
    prediction_threshold: float
    threshold_tradeoff: str
    validation_metrics: dict
    score_note: str
    limitations: list[str]


class PredictionResponse(BaseModel):
    predicted_class: int = Field(..., description="0 = not returned, 1 = returned.")
    predicted_label: Literal["not_returned", "returned"]
    return_risk_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Experimental return-risk score. Not a verified probability.",
    )
    threshold_used: float
    score_note: str
    limitation_notice: str


class ErrorResponse(BaseModel):
    detail: str
