"""Convert canonical RTO requests into the canonical model feature mapping.

This module performs no scoring. It maps valid external requests to the nine
canonical features, adds warnings, and applies the stored per-model fallback
mapping for valid but unfamiliar categories. Invalid inputs are rejected by the
request schema before reaching this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import EXPECTED_FEATURES, IGNORED_OPTIONAL_FIELDS
from .exceptions import RtoError
from .schemas import RtoPredictionRequest, RtoWarning


@dataclass(frozen=True)
class PreparedFeatures:
    values: dict[str, Any]
    warnings: list[RtoWarning]
    ignored_fields: list[str]


def _map_category(feature: str, value: str, vocabulary: dict[str, Any]) -> tuple[str, bool]:
    known_levels = list(vocabulary.get("known_levels", []))
    value_map = dict(vocabulary.get("value_map", {}))
    fallback_level = vocabulary.get("fallback_level")

    mapped = value_map.get(value, value)
    if mapped in known_levels:
        return mapped, False
    if fallback_level is not None and fallback_level in known_levels:
        return str(fallback_level), True
    raise RtoError(
        422,
        "UNSUPPORTED_CATEGORY",
        detail=[
            {
                "loc": ["body", feature],
                "msg": f"{feature} value is valid but has no safe fallback for this model version.",
                "type": "unsupported_category",
            }
        ],
    )


def prepare_features(
    request: RtoPredictionRequest, category_vocabulary: dict[str, dict[str, Any]]
) -> PreparedFeatures:
    """Build canonical feature values and warnings for a validated request."""

    warnings: list[RtoWarning] = []

    mapped_categories: dict[str, str] = {}
    for feature in ("order_type", "order_source", "district"):
        external_value = getattr(request, feature)
        mapped, used_fallback = _map_category(
            feature, external_value, category_vocabulary[feature]
        )
        mapped_categories[feature] = mapped
        if used_fallback:
            warnings.append(
                RtoWarning(
                    code="unseen_category_fallback",
                    message=(
                        f"{feature} is valid but not in this model version's known levels; "
                        "mapped to the model's fallback category."
                    ),
                    fields=[feature],
                )
            )

    delivery_charge = (
        None if request.delivery_charge is None else float(request.delivery_charge)
    )
    if delivery_charge is None:
        warnings.append(
            RtoWarning(
                code="delivery_charge_imputed",
                message=(
                    "delivery_charge was not provided; the model uses its stored training "
                    "median and marks delivery_charge_missing."
                ),
                fields=["delivery_charge"],
            )
        )

    values: dict[str, Any] = {
        "order_value": float(request.order_value),
        "zero_order_value": 1 if request.order_value == 0 else 0,
        "delivery_charge": delivery_charge,
        "delivery_charge_missing": 1 if delivery_charge is None else 0,
        "order_type": mapped_categories["order_type"],
        "order_source": mapped_categories["order_source"],
        "district": mapped_categories["district"],
        "is_cart_order": 1 if request.is_cart_order else 0,
        "order_from_promotional_event": 1
        if request.order_from_promotional_event
        else 0,
    }
    # Keep canonical ordering explicit and fail loudly if the spec drifts.
    if tuple(values.keys()) != EXPECTED_FEATURES:
        raise RuntimeError("Prepared feature order does not match the canonical feature spec.")

    ignored_fields = [
        field for field in IGNORED_OPTIONAL_FIELDS if getattr(request, field) is not None
    ]
    return PreparedFeatures(values=values, warnings=warnings, ignored_fields=ignored_fields)
