"""Separate opt-in experimental serving path for the Phase 3 RTO baseline.

This path serves the saved exploratory Logistic Regression pipeline from
``backend/ml/outputs/models/logistic_regression.joblib``. The model predicts
the historical ``isRTO`` label from the June 2019 Bangladesh dataset. It is not
a completed-RTO model, is not calibrated, and is not trained on Indian merchant
data. Production RTO serving (``RtoPredictionService``) is not changed and no
production approval check is weakened or bypassed.

The artefact was serialized by ``backend/ml/train_baselines.py`` with
``__main__.RareCategoryGrouper`` and the fitted preprocessing inside a
scikit-learn ``Pipeline``. The loader injects the identical class temporarily
while deserializing, then restores ``__main__``. It never refits or rewrites
the model or the artefact.
"""

from __future__ import annotations

import hashlib
import logging
import math
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import (
    CONTRACT_VERSION,
    EXPECTED_FEATURES,
    EXPERIMENTAL_MODEL_NAME,
    EXPERIMENTAL_MODEL_VERSION,
    RtoExperimentalSettings,
)
from .exceptions import RtoError
from .features import prepare_features
from .schemas import (
    RtoExperimentalHealthResponse,
    RtoExperimentalPredictionResponse,
    RtoPredictionRequest,
)

logger = logging.getLogger("retra.rto")

EXPERIMENTAL_NOTICE = "EXPERIMENTAL MODEL — NOT VALIDATED FOR PRODUCTION"
EXPERIMENTAL_SCORE_LABEL = "Experimental historical RTO risk score"
EXPERIMENTAL_TRAINING_NOTE = (
    "Trained on the historical isRTO label from the June 2019 Bangladesh COD dataset "
    "(1-10 June, 2,741 orders). Not trained on Indian merchant data. The score is not "
    "a calibrated probability of completed RTO."
)
EXPERIMENTAL_DISABLED_DETAIL = "Experimental RTO prediction is disabled."
EXPERIMENTAL_DISABLED_ERROR = "Experimental RTO prediction is disabled."
EXPERIMENTAL_MODEL_UNAVAILABLE_DETAIL = "Experimental RTO model is unavailable."

EXPERIMENTAL_SCORE_SEMANTICS = (
    "Experimental historical RTO risk score from an exploratory model trained on the "
    "Bangladesh June 2019 dataset's isRTO label. It is not a calibrated probability of "
    "confirmed completed RTO and is not trained on Indian merchant data."
)

EXPERIMENTAL_LIMITATIONS = [
    "Experimental model. Not validated for production.",
    (
        "Uses the historical isRTO label from a Bangladesh dataset (June 2019). "
        "It does not predict confirmed completed RTO for Indian COD orders."
    ),
    "The score is not a calibrated probability.",
    "Intended for experimentation and demonstration only. Do not use for operational order decisions.",
]

# Feature groups exactly as fitted in backend/ml/train_baselines.py.
EXPERIMENTAL_TRANSFORMER_COLUMNS: dict[str, list[str]] = {
    "num": ["order_value", "delivery_charge"],
    "bin": [
        "zero_order_value",
        "delivery_charge_missing",
        "is_cart_order",
        "order_from_promotional_event",
    ],
    "cat": ["order_type", "order_source", "district"],
}

# Category levels observed by the saved pipeline after rare-category grouping.
# Taken from the fitted OneHotEncoder categories and checked at load time.
_DISTRICT_LEVELS = [
    "Bagerhat",
    "Barisal",
    "Bogra",
    "Chandpur",
    "Chittagong (Outside City)",
    "Chittagong City",
    "Comilla",
    "Cox's-Bazar",
    "Dhaka",
    "Dhaka (Outside City)",
    "Dinajpur",
    "Faridpur",
    "Gaibandha",
    "Gazipur",
    "Jamalpur",
    "Jessore",
    "Khulna (Outside City)",
    "Khulna City",
    "Kishoreganj",
    "Kurigram",
    "Kushtia",
    "Lakshmipur",
    "Moulvibazar",
    "Mymensingh",
    "Narayanganj",
    "Netrokona",
    "Nilphamari",
    "Noakhali",
    "Other",
    "Pabna",
    "Rajshahi City",
    "Rangpur",
    "Satkhira",
    "Sherpur",
    "Sunamganj",
    "Sylhet (Outside City)",
    "Sylhet City",
    "Tangail",
    "Thakurgaon",
]

EXPERIMENTAL_CATEGORY_VOCABULARY: dict[str, dict[str, Any]] = {
    "order_type": {
        "known_levels": ["Unknown", "express", "normal"],
        "value_map": {"normal": "normal", "express": "express", "unknown": "Unknown"},
        "fallback_level": None,
    },
    "order_source": {
        "known_levels": ["Other", "android", "desktop", "mobile-site", "unknown"],
        "value_map": {
            "android": "android",
            "mobile-site": "mobile-site",
            "desktop": "desktop",
            "unknown": "unknown",
        },
        "fallback_level": "Other",
    },
    "district": {
        "known_levels": list(_DISTRICT_LEVELS),
        "value_map": {},
        "fallback_level": "Other",
    },
}


class ExperimentalModelError(Exception):
    """Safe code-based failure from the experimental loader (no paths exposed)."""

    def __init__(self, code: str, public_message: str, detail: str | None = None) -> None:
        super().__init__(f"{code}: {public_message}")
        self.code = code
        self.public_message = public_message
        self.detail = detail


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Identical copy of the transformer class in ``backend/ml/train_baselines.py``.

    The saved joblib artefact stores this class under ``__main__``. This copy
    lets the loader deserialize it without executing the training script. The
    fitted state (``columns_`` and ``keep_``) comes from the artefact itself;
    nothing is refitted.
    """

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


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_joblib_with_grouper_shim(path: Path) -> Any:
    """Deserialize the artifact with only the serialization class shim."""

    main_module = sys.modules.get("__main__")
    if main_module is None:
        return joblib.load(path)
    missing = object()
    previous = getattr(main_module, "RareCategoryGrouper", missing)
    setattr(main_module, "RareCategoryGrouper", RareCategoryGrouper)
    try:
        return joblib.load(path)
    finally:
        if previous is missing:
            delattr(main_module, "RareCategoryGrouper")
        else:
            setattr(main_module, "RareCategoryGrouper", previous)


def validate_experimental_model(model: Any) -> None:
    """Check that the loaded object is the expected Phase 3 Logistic Regression pipeline."""

    if not isinstance(model, Pipeline):
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            f"unexpected model type: {type(model).__name__}",
        )
    if list(model.named_steps.keys()) != ["preprocessor", "model"]:
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            f"unexpected pipeline steps: {list(model.named_steps.keys())}",
        )

    feature_names = [str(name) for name in getattr(model, "feature_names_in_", [])]
    if feature_names != list(EXPECTED_FEATURES):
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            f"feature order mismatch: {feature_names}",
        )

    preprocessor = model.named_steps["preprocessor"]
    if not isinstance(preprocessor, ColumnTransformer):
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            f"unexpected preprocessor type: {type(preprocessor).__name__}",
        )
    transformers = list(preprocessor.transformers)
    names = [str(item[0]) for item in transformers]
    if names != list(EXPERIMENTAL_TRANSFORMER_COLUMNS.keys()):
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            f"unexpected transformer groups: {names}",
        )
    for name, _transformer, columns in transformers:
        if list(columns) != EXPERIMENTAL_TRANSFORMER_COLUMNS[str(name)]:
            raise ExperimentalModelError(
                "model_interface_invalid",
                "Experimental RTO model failed validation.",
                f"transformer columns mismatch for {name}: {list(columns)}",
            )

    numeric_pipeline = preprocessor.named_transformers_.get("num")
    if not isinstance(numeric_pipeline, Pipeline):
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            "numeric preprocessing pipeline missing.",
        )
    numeric_steps = list(numeric_pipeline.named_steps.keys())
    if numeric_steps != ["imputer", "scaler"]:
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            f"unexpected numeric steps: {numeric_steps}",
        )
    imputer = numeric_pipeline.named_steps["imputer"]
    scaler = numeric_pipeline.named_steps["scaler"]
    statistics = np.asarray(getattr(imputer, "statistics_", []), dtype=float)
    if statistics.shape != (2,) or not np.all(np.isfinite(statistics)):
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            "numeric imputer is not fitted as expected.",
        )
    scale = np.asarray(getattr(scaler, "scale_", []), dtype=float)
    if scale.shape != (2,) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            "numeric scaler is not fitted as expected.",
        )

    categorical_pipeline = preprocessor.named_transformers_.get("cat")
    if not isinstance(categorical_pipeline, Pipeline):
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            "categorical preprocessing pipeline missing.",
        )
    categorical_steps = list(categorical_pipeline.named_steps.keys())
    if categorical_steps != ["rare_grouper", "onehot"]:
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            f"unexpected categorical steps: {categorical_steps}",
        )
    grouper = categorical_pipeline.named_steps["rare_grouper"]
    encoder = categorical_pipeline.named_steps["onehot"]
    if type(grouper) is not RareCategoryGrouper:
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            f"unexpected grouper class: {type(grouper).__name__}",
        )
    if int(getattr(grouper, "min_count", -1)) != 20 or getattr(grouper, "other_label", None) != "Other":
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            "rare-category grouper settings do not match the training configuration.",
        )
    grouper_columns = list(getattr(grouper, "columns_", []))
    if grouper_columns != ["order_type", "order_source", "district"]:
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            f"unexpected grouper columns: {grouper_columns}",
        )
    keep = getattr(grouper, "keep_", None)
    categories = [list(item) for item in getattr(encoder, "categories_", [])]
    if not isinstance(keep, dict) or len(categories) != 3:
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            "categorical encoder is not fitted as expected.",
        )
    for feature, fitted_levels in zip(
        ("order_type", "order_source", "district"), categories
    ):
        vocabulary = EXPERIMENTAL_CATEGORY_VOCABULARY[feature]
        if list(fitted_levels) != list(vocabulary["known_levels"]):
            raise ExperimentalModelError(
                "model_interface_invalid",
                "Experimental RTO model failed validation.",
                f"category vocabulary mismatch for {feature}.",
            )
        if not set(fitted_levels).issubset(set(keep.get(feature, [])) | {"Other"}):
            raise ExperimentalModelError(
                "model_interface_invalid",
                "Experimental RTO model failed validation.",
                f"rare-category keep set missing fitted levels for {feature}.",
            )

    classifier = model.named_steps["model"]
    if not isinstance(classifier, LogisticRegression):
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            f"unexpected classifier type: {type(classifier).__name__}",
        )
    if list(getattr(classifier, "classes_", [])) != [0, 1]:
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            "classifier classes are not [0, 1].",
        )
    if not callable(getattr(model, "predict_proba", None)):
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            "model has no predict_proba method.",
        )


def load_experimental_model(
    model_path: Path, expected_sha256: str
) -> tuple[Any, str]:
    """Hash-check, load and validate the experimental model. Returns model and hash."""

    path = Path(model_path)
    if not path.is_file():
        raise ExperimentalModelError(
            "artifact_missing",
            "Experimental RTO model artefact is not available.",
            f"missing artifact: {path}",
        )
    try:
        actual_hash = _sha256_file(path)
    except OSError as exc:
        raise ExperimentalModelError(
            "artifact_missing",
            "Experimental RTO model artefact is not available.",
            f"artifact read error: {exc}",
        ) from exc
    if actual_hash != expected_sha256:
        raise ExperimentalModelError(
            "artifact_integrity_failed",
            "Experimental RTO model artefact failed integrity validation.",
            "sha256 mismatch.",
        )
    try:
        model = _load_joblib_with_grouper_shim(path)
    except Exception as exc:
        raise ExperimentalModelError(
            "model_load_failed",
            "Experimental RTO model failed to load.",
            f"joblib load error: {type(exc).__name__}: {exc}",
        ) from exc
    try:
        validate_experimental_model(model)
    except ExperimentalModelError:
        raise
    except Exception as exc:
        raise ExperimentalModelError(
            "model_interface_invalid",
            "Experimental RTO model failed validation.",
            f"interface validation error: {type(exc).__name__}: {exc}",
        ) from exc
    return model, actual_hash


class RtoExperimentalService:
    """Separate experimental RTO service. Disabled by default.

    It never reads the product-return model or the production RTO model folder.
    """

    def __init__(self, settings: RtoExperimentalSettings | None = None) -> None:
        self.settings = settings or RtoExperimentalSettings()
        self.state: str = "disabled"
        self.detail: str | None = EXPERIMENTAL_DISABLED_DETAIL
        self.load_error_code: str | None = None
        self.model: Any = None
        self.model_version: str | None = None
        self.artifact_filename: str | None = None
        self.artifact_sha256: str | None = None
        self._initialise()

    def _initialise(self) -> None:
        if not self.settings.enabled:
            self.state = "disabled"
            self.detail = EXPERIMENTAL_DISABLED_DETAIL
            return

        self.state = "degraded"
        self.detail = EXPERIMENTAL_MODEL_UNAVAILABLE_DETAIL
        try:
            model, actual_hash = load_experimental_model(
                self.settings.model_path, self.settings.expected_sha256
            )
        except ExperimentalModelError as exc:
            self.load_error_code = exc.code
            self.detail = exc.public_message
            logger.warning(
                "rto_experimental_model_load_failed code=%s detail=%s",
                exc.code,
                exc.detail,
            )
            return
        except Exception as exc:  # fail closed, never fabricate a prediction
            self.load_error_code = "model_load_failed"
            self.detail = "Experimental RTO model failed to load."
            logger.warning(
                "rto_experimental_model_load_failed code=model_load_failed detail=%s: %s",
                type(exc).__name__,
                exc,
            )
            return

        self.model = model
        self.model_version = EXPERIMENTAL_MODEL_VERSION
        self.artifact_filename = Path(self.settings.model_path).name
        self.artifact_sha256 = actual_hash
        self.state = "ok"
        self.detail = None
        self.load_error_code = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.state == "ok"

    def health_snapshot(self) -> RtoExperimentalHealthResponse:
        loaded = self.is_loaded
        return RtoExperimentalHealthResponse(
            status="ok" if loaded else ("disabled" if self.state == "disabled" else "degraded"),
            enabled=self.settings.enabled,
            model_loaded=loaded,
            model_version=self.model_version if loaded else None,
            model_status="exploratory" if loaded else None,
            artifact_filename=self.artifact_filename if loaded else None,
            artifact_sha256=self.artifact_sha256 if loaded else None,
            experimental_notice=EXPERIMENTAL_NOTICE,
            training_note=EXPERIMENTAL_TRAINING_NOTE,
            detail=None if loaded else self.detail,
        )

    def _unavailable_error(self) -> RtoError:
        if self.state == "disabled":
            return RtoError(
                503, "RTO_EXPERIMENTAL_DISABLED", EXPERIMENTAL_DISABLED_ERROR
            )
        return RtoError(
            503,
            "RTO_EXPERIMENTAL_MODEL_UNAVAILABLE",
            self.detail or EXPERIMENTAL_MODEL_UNAVAILABLE_DETAIL,
        )

    def _check_merchant_currency(self, order: RtoPredictionRequest) -> None:
        if order.merchant_currency is None:
            return
        if order.merchant_currency != self.settings.merchant_currency:
            raise RtoError(
                422,
                "VALIDATION_ERROR",
                detail=[
                    {
                        "loc": ["body", "merchant_currency"],
                        "msg": "merchant_currency must equal the configured deployment currency.",
                        "type": "value_error",
                    }
                ],
            )

    def _score(self, values: dict[str, Any]) -> float:
        """Run the saved pipeline on the canonical features. Never fabricates a score."""

        if self.model is None:
            raise RtoError(
                503,
                "RTO_EXPERIMENTAL_MODEL_UNAVAILABLE",
                EXPERIMENTAL_MODEL_UNAVAILABLE_DETAIL,
            )
        frame = pd.DataFrame(
            [[values[name] for name in EXPECTED_FEATURES]],
            columns=list(EXPECTED_FEATURES),
        )
        try:
            probabilities = self.model.predict_proba(frame)
            score = float(probabilities[0][1])
        except Exception as exc:
            logger.error(
                "rto_experimental_scoring_failed error_type=%s", type(exc).__name__
            )
            raise RtoError(
                500, "INTERNAL_ERROR", "Prediction could not be produced."
            ) from exc
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            logger.error("rto_experimental_scoring_invalid_range")
            raise RtoError(
                500, "INTERNAL_ERROR", "Prediction could not be produced."
            )
        return score

    def predict(
        self, order: RtoPredictionRequest, request_id: str
    ) -> RtoExperimentalPredictionResponse:
        self._check_merchant_currency(order)

        if not self.is_loaded:
            error = self._unavailable_error()
            logger.info(
                "rto_experimental_prediction_rejected request_id=%s error_code=%s",
                request_id,
                error.error_code,
            )
            raise error

        prepared = prepare_features(order, EXPERIMENTAL_CATEGORY_VOCABULARY)
        score = round(self._score(prepared.values), 6)
        prediction_id = str(uuid.uuid4())

        logger.info(
            "rto_experimental_prediction request_id=%s prediction_id=%s "
            "model_version=%s model_status=exploratory warnings=%s",
            request_id,
            prediction_id,
            self.model_version,
            ",".join(warning.code for warning in prepared.warnings) or "none",
        )

        return RtoExperimentalPredictionResponse(
            prediction_id=prediction_id,
            order_id=order.order_id,
            contract_version=CONTRACT_VERSION,
            model_name=EXPERIMENTAL_MODEL_NAME,
            model_version=self.model_version or EXPERIMENTAL_MODEL_VERSION,
            model_status="exploratory",
            experimental=True,
            target="historical_is_rto",
            experimental_notice=EXPERIMENTAL_NOTICE,
            prediction_timestamp=datetime.now(timezone.utc),
            risk_score=score,
            score_label=EXPERIMENTAL_SCORE_LABEL,
            score_semantics=EXPERIMENTAL_SCORE_SEMANTICS,
            warnings=prepared.warnings,
            ignored_fields=prepared.ignored_fields,
            limitations=list(EXPERIMENTAL_LIMITATIONS),
        )
