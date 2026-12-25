"""Evaluate the saved best model on the untouched validation split.

test.csv is NOT used here. It has no labels. Model selection already happened
in train.py. This script loads the honest holdout model
(models/best_model.joblib, fit on the 80% training split only) and reports
metrics on the same stratified 20% validation split (seed 42).

Run from the backend folder:
    python evaluate.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from preprocessing import FEATURES, SEED, TARGET, load_training_data

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
TEST_SIZE = 0.2


def main() -> None:
    metadata_path = MODELS_DIR / "model_metadata.json"
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    threshold = float(metadata["threshold"])
    best_name = metadata["best_model"]

    df = load_training_data(BASE_DIR / "data" / "train.csv")
    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()

    # Recreate the exact same split used in train.py.
    _, X_val, _, y_val = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )

    model = joblib.load(MODELS_DIR / "best_model.joblib")
    y_proba = model.predict_proba(X_val)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    cm = confusion_matrix(y_val, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "model": best_name,
        "threshold": threshold,
        "validation_rows": int(len(y_val)),
        "roc_auc": float(roc_auc_score(y_val, y_proba)),
        "precision": float(precision_score(y_val, y_pred, zero_division=0)),
        "recall": float(recall_score(y_val, y_pred, zero_division=0)),
        "f1": float(f1_score(y_val, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "classification_report": classification_report(
            y_val, y_pred, target_names=["kept (0)", "returned (1)"], digits=4, output_dict=True
        ),
    }

    # Simple threshold table. No tuning is applied here; the threshold stays 0.5.
    threshold_rows = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
        labels = (y_proba >= t).astype(int)
        threshold_rows.append(
            {
                "threshold": t,
                "precision": round(float(precision_score(y_val, labels, zero_division=0)), 4),
                "recall": round(float(recall_score(y_val, labels, zero_division=0)), 4),
                "f1": round(float(f1_score(y_val, labels, zero_division=0)), 4),
                "predicted_return_rate": round(float(labels.mean()), 4),
            }
        )

    payload = {
        "note": (
            "Validation split only. test.csv was not used. "
            "This is a customer-return prototype, not a validated RTO system."
        ),
        "metrics": metrics,
        "threshold_analysis": threshold_rows,
    }
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / "evaluation.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=" * 64)
    print(f"Best model: {best_name}")
    print("Evaluation data: 20% stratified validation split from train.csv")
    print(f"Rows: {len(y_val):,} | Threshold: {threshold}")
    print("-" * 64)
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-score  : {metrics['f1']:.4f}")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print("-" * 64)
    print("Confusion matrix (rows = actual, cols = predicted):")
    print(f"  TN={tn:,}  FP={fp:,}")
    print(f"  FN={fn:,}  TP={tp:,}")
    print("-" * 64)
    print(pd.DataFrame(threshold_rows).to_string(index=False))
    print("=" * 64)
    print("Saved:", OUTPUTS_DIR / "evaluation.json")


if __name__ == "__main__":
    main()
