"""Shared preprocessing for the RTOShield customer-return prototype.

Design notes:
- The 13 approved features from DATA_AUDIT.md are used.
- ``order_id`` (identifier) and ``delivery_delay_days`` (not known before
  dispatch) are excluded.
- Invalid numeric values are clipped to fixed domain bounds. The bounds are
  business rules, not values learned from data, so they cannot leak target
  information. No rows are dropped and no values are invented.
- All learned steps (scaling) live inside scikit-learn pipelines and are fit
  on training data only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "returned"
ID_COLUMN = "order_id"

# Approved numeric features (8)
NUMERIC_FEATURES = [
    "customer_age",
    "past_purchase_count",
    "past_return_rate",
    "product_price",
    "discount_percent",
    "product_rating",
    "session_length_minutes",
    "num_product_views",
]

# Approved categorical features (4)
CATEGORICAL_FEATURES = [
    "device_type",
    "product_category",
    "shipping_method",
    "payment_method",
]

# Binary feature already encoded as 0/1
BINARY_FEATURES = ["used_coupon"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

EXCLUDED_FEATURES = {
    "order_id": "Identifier only. Used for submission mapping, not prediction.",
    "delivery_delay_days": "Actual delivery delay is not known before dispatch.",
}

# Domain bounds used for clipping. None means no bound on that side.
DOMAIN_BOUNDS = {
    "customer_age": (18, 100),
    "past_purchase_count": (1, None),
    "past_return_rate": (0.0, 1.0),
    "product_price": (0.0, None),
    "discount_percent": (0.0, 100.0),
    "product_rating": (1.0, 5.0),
    "session_length_minutes": (0.0, None),
    "num_product_views": (0, None),
}

INVALID_VALUE_RULES = {
    "customer_age": ("below 18", lambda s: s < 18),
    "past_purchase_count": ("below 1", lambda s: s < 1),
    "past_return_rate": ("below 0", lambda s: s < 0),
    "product_price": ("at or below 0", lambda s: s <= 0),
    "discount_percent": ("below 0", lambda s: s < 0),
    "product_rating": ("below 1", lambda s: s < 1),
    "session_length_minutes": ("at or below 0", lambda s: s <= 0),
    "num_product_views": ("below 0", lambda s: s < 0),
}


class DomainClipper(BaseEstimator, TransformerMixin):
    """Clip numeric columns to fixed domain bounds and return a DataFrame."""

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns if columns is not None else list(DOMAIN_BOUNDS.keys())

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("DomainClipper expects a pandas DataFrame.")
        out = X.copy()
        for col in self.columns:
            if col not in out.columns:
                raise KeyError(f"Missing numeric column: {col}")
            lower, upper = DOMAIN_BOUNDS[col]
            if lower is not None:
                out[col] = out[col].clip(lower=lower)
            if upper is not None:
                out[col] = out[col].clip(upper=upper)
        return out[[c for c in self.columns if c in out.columns]]


def build_preprocessor() -> ColumnTransformer:
    """Create the full preprocessing transformer for the 13 features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("clip_invalid", DomainClipper(NUMERIC_FEATURES)),
            ("scale", StandardScaler()),
        ]
    )

    categorical_pipeline = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("binary", "passthrough", BINARY_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def validate_feature_columns(df: pd.DataFrame) -> None:
    """Raise a clear error if any approved feature is missing."""
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def invalid_value_report(df: pd.DataFrame) -> dict:
    """Count rows with invalid values before cleaning. Does not modify data."""
    report = {}
    n = len(df)
    for col, (rule_name, rule_fn) in INVALID_VALUE_RULES.items():
        if col not in df.columns:
            continue
        mask = rule_fn(df[col])
        count = int(mask.sum())
        report[col] = {
            "rule": rule_name,
            "count": count,
            "percent": round(count / n * 100, 4),
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "handling": f"Clip to {DOMAIN_BOUNDS[col]}",
        }
    return report


def load_training_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load train.csv and check that it has the expected columns."""
    if path is None:
        path = Path(__file__).resolve().parent / "data" / "train.csv"
    df = pd.read_csv(path)
    validate_feature_columns(df)
    return df
