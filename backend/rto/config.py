"""Configuration and fixed contract constants for the isolated RTO subsystem."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = BACKEND_DIR / "rto_models"

# Contract identifiers. Change only with a new contract version and review.
CONTRACT_VERSION = "rto-contract-v1"
MODEL_NAME = "retra-cod-rto"
TARGET_NAME = "cod_rto"
TARGET_POSITIVE_CLASS = "completed_rto"
TARGET_NEGATIVE_CLASS = "confirmed_delivery"
TARGET_DEFINITION_VERSION = "rto-target-v1"

# External canonical categorical values (CANONICAL_FEATURE_SPEC.md).
ORDER_TYPE_VALUES: tuple[str, ...] = ("normal", "express", "unknown")
ORDER_SOURCE_VALUES: tuple[str, ...] = ("android", "mobile-site", "desktop", "other", "unknown")
PAYMENT_METHOD_VALUES: tuple[str, ...] = ("cod",)

# The nine canonical RTO model features, in fixed order.
EXPECTED_FEATURES: tuple[str, ...] = (
    "order_value",
    "zero_order_value",
    "delivery_charge",
    "delivery_charge_missing",
    "order_type",
    "order_source",
    "district",
    "is_cart_order",
    "order_from_promotional_event",
)

REQUIRED_REQUEST_FIELDS: tuple[str, ...] = (
    "order_value",
    "order_type",
    "order_source",
    "district",
    "is_cart_order",
    "order_from_promotional_event",
    "payment_method",
)

OPTIONAL_REQUEST_FIELDS: tuple[str, ...] = (
    "delivery_charge",
    "cod_amount",
    "order_id",
    "customer_key",
    "product_category",
    "item_count",
    "order_placed_at",
    "merchant_currency",
    "metadata",
)

IGNORED_OPTIONAL_FIELDS: tuple[str, ...] = (
    "cod_amount",
    "product_category",
    "item_count",
    "customer_key",
)

SCORE_SEMANTICS = (
    "Experimental RTO risk score from an uncalibrated model. Not a probability. "
    "Do not use as the only basis for cancelling or blocking an order."
)

DEFAULT_DISABLED_DETAIL = (
    "RTO prediction is disabled. No approved RTO model is configured."
)

ENABLED_ENV = "RTO_ENABLED"
ALLOW_EXPLORATORY_ENV = "RTO_ALLOW_EXPLORATORY"
MODEL_DIR_ENV = "RTO_MODEL_DIR"
MODEL_VERSION_ENV = "RTO_MODEL_VERSION"
MAX_BODY_BYTES_ENV = "RTO_MAX_BODY_BYTES"
MERCHANT_CURRENCY_ENV = "RTO_MERCHANT_CURRENCY"

# Separate opt-in experimental serving path for the Phase 3 exploratory baseline.
# Production RTO serving above stays disabled and unchanged.
EXPERIMENTAL_ENABLED_ENV = "RTO_EXPERIMENTAL_ENABLED"
EXPERIMENTAL_MODEL_PATH_ENV = "RTO_EXPERIMENTAL_MODEL_PATH"
EXPERIMENTAL_MODEL_SHA256_ENV = "RTO_EXPERIMENTAL_MODEL_SHA256"
DEFAULT_EXPERIMENTAL_MODEL_PATH = BACKEND_DIR / "ml" / "outputs" / "models" / "logistic_regression.joblib"
DEFAULT_EXPERIMENTAL_MODEL_SHA256 = (
    "8627992135a33e7b427d0673029da13d940ae0d26cdd7ed89b1b9d635b28684d"
)
EXPERIMENTAL_MODEL_NAME = "retra-cod-rto"
EXPERIMENTAL_MODEL_VERSION = "phase3-logreg-historical-rto-v0.1.0"

DEFAULT_MAX_BODY_BYTES = 16 * 1024  # 16 KB
DEFAULT_MERCHANT_CURRENCY = "INR"  # Config placeholder; merchant confirmation needed.


def _read_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false.")


def _read_model_dir() -> Path:
    raw = os.getenv(MODEL_DIR_ENV, "").strip()
    return Path(raw) if raw else DEFAULT_MODEL_DIR


def _read_model_version() -> str | None:
    raw = os.getenv(MODEL_VERSION_ENV, "").strip()
    return raw or None


def _read_max_body_bytes() -> int:
    raw = os.getenv(MAX_BODY_BYTES_ENV, str(DEFAULT_MAX_BODY_BYTES)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{MAX_BODY_BYTES_ENV} must be a positive whole number.") from exc
    if value <= 0:
        raise ValueError(f"{MAX_BODY_BYTES_ENV} must be a positive whole number.")
    return value


def _read_merchant_currency() -> str:
    raw = os.getenv(MERCHANT_CURRENCY_ENV, DEFAULT_MERCHANT_CURRENCY).strip().upper()
    if len(raw) != 3 or not raw.isascii() or not raw.isalpha():
        raise ValueError(f"{MERCHANT_CURRENCY_ENV} must be a 3-letter ISO 4217 code.")
    return raw


def _read_experimental_model_path() -> Path:
    raw = os.getenv(EXPERIMENTAL_MODEL_PATH_ENV, "").strip()
    return Path(raw) if raw else DEFAULT_EXPERIMENTAL_MODEL_PATH


def _read_experimental_sha256() -> str:
    raw = os.getenv(EXPERIMENTAL_MODEL_SHA256_ENV, "").strip().lower()
    return raw or DEFAULT_EXPERIMENTAL_MODEL_SHA256


@dataclass(frozen=True)
class RtoSettings:
    """Runtime options for the RTO subsystem only.

    Defaults keep serving disabled and point at the dedicated RTO model
    directory. Paths never overlap the product-return model directory.
    """

    enabled: bool = field(default_factory=lambda: _read_bool_env(ENABLED_ENV, False))
    model_dir: Path = field(default_factory=_read_model_dir)
    model_version: str | None = field(default_factory=_read_model_version)
    allow_exploratory: bool = field(
        default_factory=lambda: _read_bool_env(ALLOW_EXPLORATORY_ENV, False)
    )
    max_body_bytes: int = field(default_factory=_read_max_body_bytes)
    merchant_currency: str = field(default_factory=_read_merchant_currency)


@dataclass(frozen=True)
class RtoExperimentalSettings:
    """Runtime options for the separate experimental RTO serving path only.

    Disabled by default. It points at the saved Phase 3 exploratory Logistic
    Regression artefact and never at the production RTO registry or the
    product-return model.
    """

    enabled: bool = field(
        default_factory=lambda: _read_bool_env(EXPERIMENTAL_ENABLED_ENV, False)
    )
    model_path: Path = field(default_factory=_read_experimental_model_path)
    expected_sha256: str = field(default_factory=_read_experimental_sha256)
    merchant_currency: str = field(default_factory=_read_merchant_currency)


def get_rto_settings() -> RtoSettings:
    return RtoSettings()


def get_rto_experimental_settings() -> RtoExperimentalSettings:
    return RtoExperimentalSettings()
