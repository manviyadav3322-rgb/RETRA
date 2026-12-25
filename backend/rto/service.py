"""RTO service: disabled-by-default state, model registry checks, safe logging."""

from __future__ import annotations

import logging
import math
import uuid
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .config import (
    CONTRACT_VERSION,
    DEFAULT_DISABLED_DETAIL,
    EXPECTED_FEATURES,
    OPTIONAL_REQUEST_FIELDS,
    REQUIRED_REQUEST_FIELDS,
    SCORE_SEMANTICS,
    RtoSettings,
)
from .exceptions import RtoError
from .features import prepare_features
from .model_registry import (
    ModelRegistryError,
    RtoModelMetadata,
    RtoModelRegistration,
    RtoModelRegistry,
    validate_loaded_model,
)
from .schemas import (
    RtoHealthResponse,
    RtoModelInfoResponse,
    RtoPredictionRequest,
    RtoPredictionResponse,
    RtoTargetDefinitionInfo,
)

logger = logging.getLogger("retra.rto")


def build_model_info(metadata: RtoModelMetadata) -> RtoModelInfoResponse:
    """Build the documented model-info response from validated model metadata."""

    return RtoModelInfoResponse(
        model_name=metadata.model_name,
        model_version=metadata.model_version,
        contract_version=metadata.contract_version,
        model_status=metadata.model_status,
        target=RtoTargetDefinitionInfo(
            name=metadata.target.name,
            positive_class="is_rto = 1: dispatched COD order with completed RTO",
            negative_class="is_rto = 0: dispatched COD order with confirmed delivery",
            description=metadata.target.description,
            excluded_or_unresolved=list(metadata.target.excluded_or_unresolved),
            definition_version=metadata.target.definition_version,
            reference="backend/ml/TARGET_DEFINITION.md",
        ),
        training_period=metadata.training.model_dump(mode="json"),
        feature_list=list(metadata.feature_list),
        input_schema={
            "required_fields": list(REQUIRED_REQUEST_FIELDS),
            "optional_fields": list(OPTIONAL_REQUEST_FIELDS),
            "derived_features": {
                "zero_order_value": "1 when order_value == 0, else 0.",
                "delivery_charge_missing": "1 when delivery_charge is absent or null, else 0.",
            },
            "missing_value_policy": (
                "Required fields missing -> 422. delivery_charge optional; missing is handled "
                "by the training pipeline imputation and delivery_charge_missing indicator "
                "with warning delivery_charge_imputed."
            ),
        },
        category_vocabulary={
            feature: vocab.model_dump()
            for feature, vocab in metadata.category_vocabulary.items()
        },
        threshold_used=metadata.threshold_used,
        score_semantics=SCORE_SEMANTICS,
        calibration_status=metadata.calibration_status,
        explanation=metadata.explanation,
        evaluation_summary=metadata.evaluation_summary,
        limitations=list(metadata.limitations),
        approval=metadata.approval.model_dump(mode="json") if metadata.approval else None,
    )


class RtoPredictionService:
    """Holds RTO serving state and runs predictions only for an allowed model.

    Default state is ``disabled``. No product-return model, artefact or path is
    ever read or called by this class.
    """

    def __init__(
        self,
        settings: RtoSettings | None = None,
        registry: RtoModelRegistry | None = None,
    ) -> None:
        self.settings = settings or RtoSettings()
        self.registry = registry or RtoModelRegistry(self.settings.model_dir)
        self.state: str = "disabled"
        self.detail: str | None = DEFAULT_DISABLED_DETAIL
        self.load_error_code: str | None = None
        self.registration: RtoModelRegistration | None = None
        self.metadata: RtoModelMetadata | None = None
        self.model: Any = None
        self._initialise()

    def _initialise(self) -> None:
        if not self.settings.enabled:
            self.state = "disabled"
            self.detail = DEFAULT_DISABLED_DETAIL
            return

        self.state = "degraded"
        if self.settings.model_version is None:
            self.load_error_code = "model_not_configured"
            self.detail = "RTO model is not configured."
            return

        try:
            registration = self.registry.validate(self.settings.model_version)
        except ModelRegistryError as exc:
            self.load_error_code = exc.code
            self.detail = exc.public_message
            logger.warning(
                "rto_model_validation_failed code=%s detail=%s", exc.code, exc.detail
            )
            return

        self.registration = registration
        self.metadata = registration.metadata
        metadata = registration.metadata

        serving_allowed = metadata.model_status == "approved" or (
            self.settings.allow_exploratory
            and metadata.model_status in {"exploratory", "candidate"}
        )
        if not serving_allowed:
            self.load_error_code = "model_not_approved"
            self.detail = "RTO model is not approved for serving."
            return

        try:
            model = self.registry.load_model(registration)
            validate_loaded_model(model)
        except ModelRegistryError as exc:
            self.load_error_code = exc.code
            self.detail = exc.public_message
            logger.warning(
                "rto_model_load_failed code=%s detail=%s", exc.code, exc.detail
            )
            return
        except Exception as exc:  # keep API up; fail closed
            self.load_error_code = "model_load_failed"
            self.detail = "RTO model failed to load."
            logger.warning(
                "rto_model_load_failed code=model_load_failed detail=%s: %s",
                type(exc).__name__,
                exc,
            )
            return

        self.model = model
        self.state = "ok"
        self.detail = None
        self.load_error_code = None

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.metadata is not None and self.state == "ok"

    def health_snapshot(self) -> RtoHealthResponse:
        if self.state == "disabled":
            return RtoHealthResponse(
                status="disabled",
                model_loaded=False,
                model_version=None,
                model_status=None,
                contract_version=CONTRACT_VERSION,
                detail=self.detail or DEFAULT_DISABLED_DETAIL,
            )
        if self.state == "ok" and self.metadata is not None:
            return RtoHealthResponse(
                status="ok",
                model_loaded=True,
                model_version=self.metadata.model_version,
                model_status=self.metadata.model_status,
                contract_version=CONTRACT_VERSION,
                detail=None,
            )
        return RtoHealthResponse(
            status="degraded",
            model_loaded=False,
            model_version=None,
            model_status=(
                self.metadata.model_status if self.metadata is not None else None
            ),
            contract_version=CONTRACT_VERSION,
            detail=self.detail or "RTO model is unavailable.",
        )

    def _unavailable_error(self) -> RtoError:
        if self.state == "disabled":
            return RtoError(503, "RTO_DISABLED", self.detail or DEFAULT_DISABLED_DETAIL)
        return RtoError(
            503,
            "RTO_MODEL_UNAVAILABLE",
            self.detail or "RTO model is unavailable.",
        )

    def _check_merchant_currency(self, order: RtoPredictionRequest) -> None:
        if order.merchant_currency is None:
            return
        configured = self.settings.merchant_currency
        if order.merchant_currency != configured:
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
        """Run the loaded model and validate its score. Never fabricates a score."""

        if self.model is None or self.metadata is None:
            raise RtoError(503, "RTO_MODEL_UNAVAILABLE", "RTO model is unavailable.")
        frame = pd.DataFrame(
            [[values[name] for name in EXPECTED_FEATURES]],
            columns=list(EXPECTED_FEATURES),
        )
        try:
            if callable(getattr(self.model, "predict_score", None)):
                raw_score = self.model.predict_score(frame)
                if isinstance(raw_score, (list, tuple)) or hasattr(raw_score, "__len__"):
                    raw_score = raw_score[0]
                score = float(raw_score)
            elif callable(getattr(self.model, "predict_proba", None)):
                classes = getattr(self.model, "classes_", None)
                steps = getattr(self.model, "named_steps", None)
                if classes is None and steps is not None:
                    try:
                        classes = steps["classifier"].classes_
                    except Exception:
                        classes = None
                if list(classes or []) != [0, 1]:
                    raise ValueError("unexpected classifier classes")
                probabilities = self.model.predict_proba(frame)
                score = float(probabilities[0][1])
            else:
                raise ValueError("model has no supported scoring method")
        except RtoError:
            raise
        except Exception as exc:
            logger.error("rto_scoring_failed error_type=%s", type(exc).__name__)
            raise RtoError(500, "INTERNAL_ERROR", "Prediction could not be produced.") from exc
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            logger.error("rto_scoring_invalid_range")
            raise RtoError(500, "INTERNAL_ERROR", "Prediction could not be produced.")
        return score

    def predict(self, order: RtoPredictionRequest, request_id: str) -> RtoPredictionResponse:
        self._check_merchant_currency(order)

        if not self.is_loaded or self.metadata is None:
            error = self._unavailable_error()
            logger.info(
                "rto_prediction_rejected request_id=%s error_code=%s",
                request_id,
                error.error_code,
            )
            raise error

        vocabulary = {
            feature: vocab.model_dump()
            for feature, vocab in self.metadata.category_vocabulary.items()
        }
        prepared = prepare_features(order, vocabulary)
        score = round(self._score(prepared.values), 6)
        threshold = self.metadata.threshold_used
        flagged = score >= threshold
        prediction_id = str(uuid.uuid4())

        logger.info(
            "rto_prediction request_id=%s prediction_id=%s model_version=%s "
            "model_status=%s flagged=%s warnings=%s",
            request_id,
            prediction_id,
            self.metadata.model_version,
            self.metadata.model_status,
            flagged,
            ",".join(warning.code for warning in prepared.warnings) or "none",
        )

        return RtoPredictionResponse(
            prediction_id=prediction_id,
            order_id=order.order_id,
            contract_version=CONTRACT_VERSION,
            model_name=self.metadata.model_name,
            model_version=self.metadata.model_version,
            model_status=self.metadata.model_status,
            target="cod_rto",
            prediction_timestamp=datetime.now(timezone.utc),
            risk_score=score,
            threshold_used=threshold,
            flagged_for_review=flagged,
            risk_band=None,
            score_semantics=SCORE_SEMANTICS,
            explanation=None,
            warnings=prepared.warnings,
            ignored_fields=prepared.ignored_fields,
            limitations=list(self.metadata.limitations),
        )

    def model_info(self) -> RtoModelInfoResponse:
        if not self.is_loaded or self.metadata is None:
            raise self._unavailable_error()
        return build_model_info(self.metadata)
