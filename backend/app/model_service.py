"""Load the saved pipeline and run predictions with input checks."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from preprocessing import CATEGORICAL_FEATURES, FEATURES

from .config import (
    LIMITATION_NOTICE,
    MODEL_LIMITATIONS,
    SCORE_NOTE,
    TARGET_DEFINITION,
    THRESHOLD_TRADEOFF,
    Settings,
)
from .schemas import ALLOWED_CATEGORIES, PredictionRequest


class ModelService:
    """Holds the loaded model and metadata. Load failures are kept for /health."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.model: Pipeline | None = None
        self.metadata: dict | None = None
        self.load_error: str | None = None
        self.model_type: str | None = None
        self.input_features: list[str] = []
        try:
            self._load()
        except Exception as exc:  # keep the API up so /health can report the problem
            self.load_error = f"{type(exc).__name__}: {exc}"

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.metadata is not None

    def _load(self) -> None:
        model_path = Path(self.settings.model_path)
        metadata_path = Path(self.settings.metadata_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        model = joblib.load(model_path)
        with metadata_path.open("r", encoding="utf-8") as fh:
            metadata = json.load(fh)

        self._check_model(model, metadata)
        self.model = model
        self.metadata = metadata
        self.model_type = type(model.named_steps["classifier"]).__name__
        self.input_features = list(FEATURES)
        self.load_error = None

    def _check_model(self, model, metadata: dict) -> None:
        if not isinstance(model, Pipeline):
            raise TypeError("Saved model is not a scikit-learn Pipeline.")
        for step in ("preprocessor", "classifier"):
            if step not in model.named_steps:
                raise ValueError(f"Saved pipeline has no '{step}' step.")

        preprocessor = model.named_steps["preprocessor"]
        columns: list[str] = []
        for _, transformer, cols in preprocessor.transformers:
            if isinstance(transformer, str) and transformer == "drop":
                continue
            if isinstance(cols, list):
                columns.extend(cols)
        if len(columns) != len(FEATURES) or set(columns) != set(FEATURES):
            raise ValueError(
                "Saved pipeline does not expect the 13 approved features: "
                f"{columns}"
            )
        # The pipeline selects columns by name, so input column order is flexible.
        self.pipeline_columns = columns

        classes = list(model.named_steps["classifier"].classes_)
        if classes != [0, 1]:
            raise ValueError(f"Unexpected classifier classes: {classes}")

        encoder = preprocessor.named_transformers_["categorical"]
        for col, levels in zip(CATEGORICAL_FEATURES, encoder.categories_):
            saved_levels = tuple(str(level) for level in levels)
            if set(saved_levels) != set(ALLOWED_CATEGORIES[col]):
                raise ValueError(
                    f"Allowed values for {col} do not match the saved encoder: "
                    f"{saved_levels}"
                )

        if list(metadata.get("features", [])) != list(FEATURES):
            raise ValueError("Metadata feature list does not match the approved features.")

    def model_info(self) -> dict:
        if not self.is_loaded:
            raise RuntimeError("Model is not loaded.")
        metadata = self.metadata or {}
        feature_counts = metadata.get("feature_counts", {})
        best = metadata.get("best_validation_metrics", {})
        artifact_note = metadata.get("saved_artifacts", {}).get(
            "best_model.joblib", "Saved best pipeline."
        )
        return {
            "model_type": self.model_type,
            "model_artifact": f"models/{Path(self.settings.model_path).name}",
            "model_fit": artifact_note,
            "pipeline_steps": list(self.model.named_steps.keys()),
            "approved_features": list(FEATURES),
            "feature_groups": {
                "numeric": list(feature_counts.get("numeric", [])),
                "categorical": list(feature_counts.get("categorical", [])),
                "binary": list(feature_counts.get("binary", [])),
            },
            "excluded_features": dict(metadata.get("excluded_features", {})),
            "target": {
                "name": str(metadata.get("target", "returned")),
                "positive_class": str(
                    metadata.get("positive_class", "returned = 1")
                ),
                "description": TARGET_DEFINITION,
            },
            "prediction_threshold": self.settings.default_threshold,
            "threshold_tradeoff": THRESHOLD_TRADEOFF,
            "validation_metrics": {
                "note": "Holdout validation split (20% of train.csv). "
                "Values at threshold 0.5; test.csv was not used.",
                "rows": metadata.get("split", {}).get("validation_rows"),
                "roc_auc": best.get("roc_auc"),
                "precision": best.get("precision"),
                "recall": best.get("recall"),
                "f1": best.get("f1"),
                "accuracy": best.get("accuracy"),
                "confusion_matrix": best.get("confusion_matrix"),
            },
            "score_note": SCORE_NOTE,
            "limitations": list(MODEL_LIMITATIONS),
        }

    def predict(self, order: PredictionRequest, threshold: float) -> dict:
        if not self.is_loaded:
            raise RuntimeError("Model is not loaded.")
        values = order.model_dump()
        frame = pd.DataFrame(
            [[values[col] for col in FEATURES]], columns=list(FEATURES)
        )
        classes = list(self.model.named_steps["classifier"].classes_)
        probabilities = self.model.predict_proba(frame)[0]
        score = float(probabilities[classes.index(1)])
        predicted_class = 1 if score >= threshold else 0
        return {
            "predicted_class": predicted_class,
            "predicted_label": "returned" if predicted_class == 1 else "not_returned",
            "return_risk_score": round(score, 6),
            "threshold_used": threshold,
            "score_note": SCORE_NOTE,
            "limitation_notice": LIMITATION_NOTICE,
        }
