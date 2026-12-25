"""Registry and validation interface for future approved RTO model artefacts.

No RTO model is shipped. This module defines how a future model version is
registered under ``backend/rto_models/<version>/`` and verifies target metadata,
feature list, contract compatibility, artefact integrity and status/approval
before any model can be loaded. It never reads the product-return model folder.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import joblib
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .config import (
    CONTRACT_VERSION,
    EXPECTED_FEATURES,
    MODEL_NAME,
    ORDER_SOURCE_VALUES,
    ORDER_TYPE_VALUES,
    TARGET_DEFINITION_VERSION,
    TARGET_NAME,
    TARGET_NEGATIVE_CLASS,
    TARGET_POSITIVE_CLASS,
)

_VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.joblib$")
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")


class ModelRegistryError(Exception):
    """A safe, code-based failure from RTO model registration or loading.

    ``public_message`` contains no paths, stack traces or model internals and
    is safe to expose through health/error responses. ``detail`` is for server
    diagnostics and must not be returned to callers.
    """

    def __init__(self, code: str, public_message: str, detail: str | None = None) -> None:
        super().__init__(f"{code}: {public_message}")
        self.code = code
        self.public_message = public_message
        self.detail = detail


class RtoTargetMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["cod_rto"]
    positive_class: Literal["completed_rto"]
    negative_class: Literal["confirmed_delivery"]
    definition_version: Literal["rto-target-v1"]
    description: str = Field(min_length=1)
    excluded_or_unresolved: list[str] = Field(min_length=1)

    @field_validator("name", "positive_class", "negative_class", "definition_version")
    @classmethod
    def check_exact_target_tokens(cls, value: str) -> str:
        return value


class RtoTrainingMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    market: str = Field(min_length=1)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    placement_period: str = Field(min_length=1)
    extracted_at: datetime
    maturity_verified: bool

    @field_validator("extracted_at")
    @classmethod
    def check_extracted_at_offset(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("extracted_at must include a UTC offset or Z.")
        return value


class CategoryVocabulary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    known_levels: list[str] = Field(min_length=1)
    value_map: dict[str, str] = Field(default_factory=dict)
    fallback_level: str | None = None

    @field_validator("known_levels")
    @classmethod
    def check_known_levels_unique(cls, value: list[str]) -> list[str]:
        if any(not item for item in value):
            raise ValueError("known_levels entries must be non-empty.")
        if len(set(value)) != len(value):
            raise ValueError("known_levels must not contain duplicates.")
        return value

    @field_validator("value_map")
    @classmethod
    def check_value_map_entries(cls, value: dict[str, str]) -> dict[str, str]:
        for key, mapped in value.items():
            if not key or not mapped:
                raise ValueError("value_map keys and values must be non-empty.")
        return value


class ApprovalMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved_by: str = Field(min_length=1)
    approved_at: datetime
    evidence: str | None = None

    @field_validator("approved_at")
    @classmethod
    def check_approved_at_offset(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("approved_at must include a UTC offset or Z.")
        return value


class ArtefactMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str
    sha256: str

    @field_validator("filename")
    @classmethod
    def check_filename(cls, value: str) -> str:
        if not _FILENAME_RE.fullmatch(value) or Path(value).name != value:
            raise ValueError("artefact filename must be a simple .joblib filename.")
        return value

    @field_validator("sha256")
    @classmethod
    def check_sha256(cls, value: str) -> str:
        if not _SHA256_RE.fullmatch(value):
            raise ValueError("artefact sha256 must be 64 lower-case hexadecimal characters.")
        return value


class RtoModelMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: Literal["retra-cod-rto"]
    model_version: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{2,63}$")
    contract_version: Literal["rto-contract-v1"]
    model_status: Literal["exploratory", "candidate", "approved"]
    target: RtoTargetMetadata
    training: RtoTrainingMetadata
    feature_list: list[str]
    category_vocabulary: dict[str, CategoryVocabulary]
    threshold_used: float = Field(gt=0.0, lt=1.0, allow_inf_nan=False)
    score_semantics: str = Field(min_length=1)
    calibration_status: Literal["not_calibrated", "calibrated"] = "not_calibrated"
    explanation: dict[str, Any] | None = None
    evaluation_summary: dict[str, Any]
    limitations: list[str] = Field(min_length=1)
    approval: ApprovalMetadata | None = None
    artefact: ArtefactMetadata

    @field_validator("feature_list")
    @classmethod
    def check_feature_order(cls, value: list[str]) -> list[str]:
        if list(value) != list(EXPECTED_FEATURES):
            raise ValueError(
                "feature_list must match the canonical 9 RTO features in fixed order."
            )
        return list(value)

    @field_validator("score_semantics")
    @classmethod
    def check_score_semantics(cls, value: str) -> str:
        if "not a probability" not in value.lower():
            raise ValueError("score_semantics must state that the score is not a probability.")
        return value

    @model_validator(mode="after")
    def check_vocabulary_and_status(self) -> "RtoModelMetadata":
        expected_keys = {"order_type", "order_source", "district"}
        if set(self.category_vocabulary) != expected_keys:
            raise ValueError(
                "category_vocabulary must contain exactly order_type, order_source and district."
            )

        closed_allowed: dict[str, tuple[str, ...]] = {
            "order_type": ORDER_TYPE_VALUES,
            "order_source": ORDER_SOURCE_VALUES,
        }
        for feature, vocab in self.category_vocabulary.items():
            known = set(vocab.known_levels)
            if vocab.fallback_level is not None and vocab.fallback_level not in known:
                raise ValueError(
                    f"{feature} fallback_level must be one of known_levels."
                )
            for mapped in vocab.value_map.values():
                if mapped not in known:
                    raise ValueError(
                        f"{feature} value_map targets must be in known_levels."
                    )
            if feature in closed_allowed:
                allowed = set(closed_allowed[feature])
                if not set(vocab.value_map).issubset(allowed):
                    raise ValueError(
                        f"{feature} value_map keys must be canonical contract values."
                    )
                for canonical in allowed:
                    if not (
                        canonical in known
                        or canonical in vocab.value_map
                        or vocab.fallback_level is not None
                    ):
                        raise ValueError(
                            f"{feature} canonical value {canonical!r} has no mapping or fallback."
                        )
                if feature == "order_source" and vocab.fallback_level is None:
                    raise ValueError("order_source requires a fallback_level for 'other'.")
            else:
                if vocab.fallback_level is None:
                    raise ValueError(
                        "district requires a fallback_level so valid unseen districts are accepted."
                    )

        if self.model_status == "approved":
            if not self.training.maturity_verified:
                raise ValueError("An approved RTO model requires verified outcome maturity.")
            if self.approval is None:
                raise ValueError("An approved RTO model requires approval metadata.")
            if not self.evaluation_summary:
                raise ValueError("An approved RTO model requires an evaluation summary.")
        else:
            if self.approval is not None:
                raise ValueError("Only approved models may carry approval metadata.")
        return self


@dataclass(frozen=True)
class RtoModelRegistration:
    metadata: RtoModelMetadata
    version_dir: Path
    artifact_path: Path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_pipeline_columns(model: Any) -> list[str]:
    steps = getattr(model, "named_steps", None)
    if steps is None:
        return []
    try:
        preprocessor = steps["preprocessor"]
    except Exception:
        return []
    transformers = getattr(preprocessor, "transformers", None)
    if not transformers:
        return []
    columns: list[str] = []
    for item in transformers:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            continue
        _, transformer, cols = item
        if isinstance(transformer, str) and transformer == "drop":
            continue
        if isinstance(cols, list):
            columns.extend(str(col) for col in cols)
    return columns


def validate_loaded_model(model: Any) -> None:
    """Reject pipelines or objects that do not match the RTO feature contract.

    This catches, for example, the 13-feature product-return pipeline even if a
    misconfigured registry pointed at it.
    """

    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None:
        names = [str(name) for name in feature_names]
        if names != list(EXPECTED_FEATURES):
            raise ModelRegistryError(
                "model_interface_invalid",
                "RTO model does not match the RTO serving interface.",
                f"feature_names_in_ mismatch: {names}",
            )

    columns = _extract_pipeline_columns(model)
    if columns and columns != list(EXPECTED_FEATURES):
        raise ModelRegistryError(
            "model_interface_invalid",
            "RTO model does not match the RTO serving interface.",
            f"pipeline columns mismatch: {columns}",
        )

    steps = getattr(model, "named_steps", None)
    if steps is not None:
        try:
            classifier = steps["classifier"]
        except Exception:
            classifier = None
        if classifier is not None and hasattr(classifier, "classes_"):
            classes = list(getattr(classifier, "classes_", []))
            if classes != [0, 1]:
                raise ModelRegistryError(
                    "model_interface_invalid",
                    "RTO model does not match the RTO serving interface.",
                    f"classifier classes mismatch: {classes}",
                )

    if not (
        callable(getattr(model, "predict_score", None))
        or callable(getattr(model, "predict_proba", None))
    ):
        raise ModelRegistryError(
            "model_interface_invalid",
            "RTO model does not match the RTO serving interface.",
            "model exposes neither predict_score nor predict_proba",
        )


class RtoModelRegistry:
    """Validate and load versioned RTO model artefacts from a dedicated folder."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)

    def list_versions(self) -> list[str]:
        if not self.model_dir.is_dir():
            return []
        return sorted(
            item.name
            for item in self.model_dir.iterdir()
            if item.is_dir() and _VERSION_RE.fullmatch(item.name)
        )

    def validate(self, version: str | None) -> RtoModelRegistration:
        """Validate metadata, target, features, contract and artefact integrity.

        This deliberately does not deserialize the artefact. Loading happens
        only after status/serving policy checks pass.
        """

        if not version or not _VERSION_RE.fullmatch(version):
            raise ModelRegistryError(
                "model_not_configured",
                "RTO model is not configured.",
                f"invalid model version: {version!r}",
            )
        base = self.model_dir.resolve()
        if not base.is_dir():
            raise ModelRegistryError(
                "model_not_configured",
                "RTO model is not configured.",
                f"model directory missing: {base}",
            )
        version_dir = (base / version).resolve()
        if version_dir.parent != base or not version_dir.is_dir():
            raise ModelRegistryError(
                "metadata_missing",
                "RTO model metadata is not available.",
                f"version directory missing or unsafe: {version}",
            )

        metadata_path = version_dir / "metadata.json"
        if not metadata_path.is_file():
            raise ModelRegistryError(
                "metadata_missing",
                "RTO model metadata is not available.",
                f"metadata file missing in {version}",
            )
        try:
            with metadata_path.open("r", encoding="utf-8") as handle:
                raw_metadata = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise ModelRegistryError(
                "metadata_invalid",
                "RTO model metadata failed validation.",
                f"metadata read error: {exc}",
            ) from exc
        try:
            metadata = RtoModelMetadata.model_validate(raw_metadata)
        except ValidationError as exc:
            raise ModelRegistryError(
                "metadata_invalid",
                "RTO model metadata failed validation.",
                f"metadata schema error: {exc}",
            ) from exc

        if metadata.model_version != version:
            raise ModelRegistryError(
                "metadata_invalid",
                "RTO model metadata failed validation.",
                f"metadata version {metadata.model_version!r} != directory {version!r}",
            )
        if metadata.contract_version != CONTRACT_VERSION:
            raise ModelRegistryError(
                "metadata_invalid",
                "RTO model metadata failed validation.",
                f"contract version mismatch: {metadata.contract_version!r}",
            )
        if metadata.model_name != MODEL_NAME:
            raise ModelRegistryError(
                "metadata_invalid",
                "RTO model metadata failed validation.",
                f"model name mismatch: {metadata.model_name!r}",
            )
        if (
            metadata.target.name != TARGET_NAME
            or metadata.target.positive_class != TARGET_POSITIVE_CLASS
            or metadata.target.negative_class != TARGET_NEGATIVE_CLASS
            or metadata.target.definition_version != TARGET_DEFINITION_VERSION
        ):
            raise ModelRegistryError(
                "metadata_invalid",
                "RTO model metadata failed validation.",
                "target metadata does not match the completed-RTO target.",
            )
        if list(metadata.feature_list) != list(EXPECTED_FEATURES):
            raise ModelRegistryError(
                "metadata_invalid",
                "RTO model metadata failed validation.",
                "feature list mismatch.",
            )
        if metadata.training.currency and not _CURRENCY_RE.fullmatch(metadata.training.currency):
            raise ModelRegistryError(
                "metadata_invalid",
                "RTO model metadata failed validation.",
                "training currency is not ISO 4217.",
            )

        artifact_path = (version_dir / metadata.artefact.filename).resolve()
        if artifact_path.parent != version_dir or not artifact_path.is_file():
            raise ModelRegistryError(
                "artifact_missing",
                "RTO model artefact is not available.",
                f"artefact missing or outside version directory: {metadata.artefact.filename}",
            )
        try:
            actual_hash = _sha256_file(artifact_path)
        except OSError as exc:
            raise ModelRegistryError(
                "artifact_missing",
                "RTO model artefact is not available.",
                f"artefact read error: {exc}",
            ) from exc
        if actual_hash != metadata.artefact.sha256:
            raise ModelRegistryError(
                "artifact_integrity_failed",
                "RTO model artefact failed integrity validation.",
                "sha256 mismatch.",
            )

        return RtoModelRegistration(
            metadata=metadata,
            version_dir=version_dir,
            artifact_path=artifact_path,
        )

    def load_model(self, registration: RtoModelRegistration) -> Any:
        """Deserialize a validated artefact without any ``__main__`` shims."""

        try:
            model = joblib.load(registration.artifact_path)
        except Exception as exc:
            raise ModelRegistryError(
                "model_load_failed",
                "RTO model failed to load.",
                f"joblib load error: {type(exc).__name__}: {exc}",
            ) from exc
        try:
            validate_loaded_model(model)
        except ModelRegistryError:
            raise
        except Exception as exc:
            raise ModelRegistryError(
                "model_interface_invalid",
                "RTO model does not match the RTO serving interface.",
                f"interface validation error: {type(exc).__name__}: {exc}",
            ) from exc
        return model
