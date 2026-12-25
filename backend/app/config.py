"""API settings and user-facing notices."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]

THRESHOLD_ENV = "RTO_RETURN_THRESHOLD"
CORS_ENV = "RTO_CORS_ORIGINS"
DEFAULT_THRESHOLD = 0.4

DEFAULT_CORS_ORIGINS = (
    "http://localhost:3000,http://127.0.0.1:3000,"
    "http://localhost:5173,http://127.0.0.1:5173"
)

TARGET_DEFINITION = (
    "returned = 1 means the customer returned the product. "
    "It does not mean a shipment failed or came back to the warehouse. "
    "This is a customer-return model, not a COD RTO (return to origin) model."
)

SCORE_NOTE = (
    "Experimental return-risk score from the saved Random Forest pipeline. "
    "It is not verified as a calibrated probability of return."
)

LIMITATION_NOTICE = (
    "Prototype only. Not production-validated and not reliable for real business "
    "decisions. Predicts customer product returns, not COD RTO."
)

THRESHOLD_TRADEOFF = (
    "Default threshold is 0.4. It favors recall over precision: on the validation "
    "split it found 88.3% of returns, but only 49.7% of flagged orders were real "
    "returns. It flagged 84.3% of orders as likely returns while the actual return "
    "rate was 47.5%. Raise the threshold to reduce false positives. A high score "
    "is not proof that a customer will return the product."
)

MODEL_LIMITATIONS = [
    LIMITATION_NOTICE,
    "The target is a customer product return (returned = 1). "
    "This is not a COD RTO (return to origin) model.",
    "Validation ROC-AUC is about 0.592, only slightly above random guessing (0.50). "
    "The 13 features separate returns weakly.",
    SCORE_NOTE,
    "The model was trained on train.csv only. That file has many impossible values "
    "and may contain synthetic patterns. Performance on real orders is unknown.",
    THRESHOLD_TRADEOFF,
]


def _read_default_threshold() -> float:
    raw = os.getenv(THRESHOLD_ENV, str(DEFAULT_THRESHOLD))
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{THRESHOLD_ENV} must be a number between 0 and 1.") from exc
    if not 0.0 < value < 1.0:
        raise ValueError(f"{THRESHOLD_ENV} must be between 0 and 1 (exclusive).")
    return value


def _read_cors_origins() -> list[str]:
    raw = os.getenv(CORS_ENV, DEFAULT_CORS_ORIGINS)
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS.split(","))


@dataclass(frozen=True)
class Settings:
    """Paths and runtime options for the API."""

    model_path: Path = BACKEND_DIR / "models" / "best_model.joblib"
    metadata_path: Path = BACKEND_DIR / "models" / "model_metadata.json"
    default_threshold: float = field(default_factory=_read_default_threshold)
    cors_origins: list[str] = field(default_factory=_read_cors_origins)


def get_settings() -> Settings:
    return Settings()


settings = get_settings()
