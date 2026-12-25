"""Train and compare baseline models for the RTOShield prototype.

This is a customer-return risk prototype. It is not a validated RTO system.

Run from the backend folder:
    python train.py

The script:
1. Loads train.csv only. test.csv is never used for model selection.
2. Splits train.csv into stratified train/validation sets (seed 42).
3. Trains Logistic Regression (baseline), Random Forest, and
   HistGradientBoosting inside full scikit-learn pipelines.
4. Reports ROC-AUC, precision, recall, F1 and confusion matrix.
5. Saves charts, metrics, the best pipeline, and a full-data refit.
"""

from __future__ import annotations

import json
import platform
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from preprocessing import (
    CATEGORICAL_FEATURES,
    EXCLUDED_FEATURES,
    FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    SEED,
    TARGET,
    build_preprocessor,
    invalid_value_report,
    load_training_data,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

TEST_SIZE = 0.2
THRESHOLD = 0.5

MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "HistGradientBoosting",
}


def make_models() -> dict[str, Pipeline]:
    """Build each model as a pipeline: preprocessing + classifier."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=SEED),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    # Depth and leaf limits reduce memory use and overfitting.
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=18,
                        min_samples_leaf=50,
                        random_state=SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        early_stopping=True,
                        n_iter_no_change=20,
                        random_state=SEED,
                    ),
                ),
            ]
        ),
    }


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    """Compute the metrics required by the project."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def plot_roc_curves(roc_data: dict, path: Path) -> None:
    plt.figure(figsize=(7, 6))
    for key, data in roc_data.items():
        plt.plot(
            data["fpr"],
            data["tpr"],
            linewidth=2,
            label=f"{MODEL_NAMES[key]} (AUC = {data['auc']:.4f})",
        )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Validation ROC Curves — Customer Return Risk (Prototype)")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_model_comparison(results: dict, path: Path) -> None:
    metric_keys = ["roc_auc", "precision", "recall", "f1"]
    metric_labels = ["ROC-AUC", "Precision", "Recall", "F1-score"]
    model_keys = list(results.keys())
    x = np.arange(len(metric_keys))
    width = 0.25

    plt.figure(figsize=(9, 5.5))
    for i, key in enumerate(model_keys):
        values = [results[key][m] for m in metric_keys]
        bars = plt.bar(x + (i - 1) * width, values, width, label=MODEL_NAMES[key])
        for bar, val in zip(bars, values):
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    plt.xticks(x, metric_labels)
    plt.ylim(0, 1)
    plt.ylabel("Score on validation split (threshold = 0.5)")
    plt.title("Model Comparison — Customer Return Risk (Prototype)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion_matrices(results: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.2))
    if len(results) == 1:
        axes = [axes]

    for ax, (key, metrics) in zip(axes, results.items()):
        cm = metrics["confusion_matrix"]
        matrix = np.array(
            [[cm["true_negative"], cm["false_positive"]],
             [cm["false_negative"], cm["true_positive"]]]
        )
        ax.imshow(matrix, cmap="Blues")
        ax.set_xticks([0, 1], ["Predicted 0", "Predicted 1"])
        ax.set_yticks([0, 1], ["Actual 0", "Actual 1"])
        ax.set_title(MODEL_NAMES[key], fontsize=10)
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{matrix[i, j]:,}",
                    ha="center",
                    va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black",
                    fontsize=11,
                )
    fig.suptitle(
        "Validation Confusion Matrices (threshold = 0.5) — Customer Return Risk (Prototype)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading training data (train.csv only)...")
    df = load_training_data(DATA_DIR / "train.csv")

    X = df[FEATURES].copy()
    y = df[TARGET].astype(int).copy()

    # --- Cleaning report (before clipping) ---
    cleaning_report = {
        "policy": (
            "Clip impossible numeric values to fixed domain bounds. "
            "No rows dropped. No values imputed or invented. "
            "No target changes. test.csv is not modified."
        ),
        "invalid_values_before_cleaning": invalid_value_report(df),
    }
    with open(OUTPUTS_DIR / "cleaning_report.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, indent=2)

    print("\nInvalid values found in train.csv (clipped inside the pipeline):")
    for col, info in cleaning_report["invalid_values_before_cleaning"].items():
        print(f"  {col:24s} {info['rule']:15s} {info['count']:6d} ({info['percent']:.2f}%)")

    # --- Stratified split (fixed seed) ---
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=SEED,
    )
    print(f"\nTrain rows: {len(X_train):,} | Validation rows: {len(X_val):,}")
    print(
        "Validation return rate: "
        f"{y_val.mean() * 100:.2f}% (train: {y_train.mean() * 100:.2f}%)"
    )

    models = make_models()
    results = {}
    roc_data = {}
    fitted_pipelines = {}

    for key, pipeline in models.items():
        print(f"\nTraining {MODEL_NAMES[key]} ...")
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start

        y_proba = pipeline.predict_proba(X_val)[:, 1]
        y_pred = (y_proba >= THRESHOLD).astype(int)

        metrics = compute_metrics(y_val, y_pred, y_proba)
        metrics["fit_seconds"] = round(fit_seconds, 2)
        results[key] = metrics
        fitted_pipelines[key] = pipeline

        fpr, tpr, _ = roc_curve(y_val, y_proba)
        roc_data[key] = {"fpr": fpr, "tpr": tpr, "auc": metrics["roc_auc"]}

        print(
            f"  ROC-AUC={metrics['roc_auc']:.4f} | Precision={metrics['precision']:.4f} | "
            f"Recall={metrics['recall']:.4f} | F1={metrics['f1']:.4f} | "
            f"Accuracy={metrics['accuracy']:.4f} | fit={fit_seconds:.1f}s"
        )

    # --- Charts ---
    plot_roc_curves(roc_data, OUTPUTS_DIR / "roc_curves.png")
    plot_model_comparison(results, OUTPUTS_DIR / "model_comparison.png")
    plot_confusion_matrices(results, OUTPUTS_DIR / "confusion_matrices.png")

    # --- Save metrics table ---
    rows = []
    for key in results:
        m = results[key]
        cm = m["confusion_matrix"]
        rows.append(
            {
                "model": MODEL_NAMES[key],
                "roc_auc": round(m["roc_auc"], 4),
                "precision": round(m["precision"], 4),
                "recall": round(m["recall"], 4),
                "f1": round(m["f1"], 4),
                "accuracy": round(m["accuracy"], 4),
                "true_negative": cm["true_negative"],
                "false_positive": cm["false_positive"],
                "false_negative": cm["false_negative"],
                "true_positive": cm["true_positive"],
                "fit_seconds": m["fit_seconds"],
            }
        )
    comparison_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    comparison_df.to_csv(OUTPUTS_DIR / "model_comparison.csv", index=False)

    # --- Select best model by validation ROC-AUC (tie-break: F1) ---
    best_key = max(results, key=lambda k: (results[k]["roc_auc"], results[k]["f1"]))
    best_pipeline = fitted_pipelines[best_key]

    # Save the honest holdout model (fit on the 80% training split only)
    joblib.dump(best_pipeline, MODELS_DIR / "best_model.joblib")
    joblib.dump(best_pipeline.named_steps["preprocessor"], MODELS_DIR / "preprocessor.joblib")

    # Refit the selected model on all of train.csv for later phases.
    # This full model has NO untouched holdout, so use it only after approval.
    full_pipeline = clone(best_pipeline)
    start = time.perf_counter()
    full_pipeline.fit(X, y)
    full_fit_seconds = time.perf_counter() - start
    joblib.dump(full_pipeline, MODELS_DIR / "best_model_full.joblib")

    metadata = {
        "project": "RTOShield — customer return risk prototype (not validated Indian COD RTO)",
        "target": TARGET,
        "positive_class": "returned = 1 (customer returned the item)",
        "features": FEATURES,
        "feature_counts": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "binary": ["used_coupon"],
        },
        "excluded_features": EXCLUDED_FEATURES,
        "threshold": THRESHOLD,
        "random_seed": SEED,
        "split": {
            "method": "stratified train/validation split",
            "validation_fraction": TEST_SIZE,
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_val)),
        },
        "selection_metric": "validation ROC-AUC (tie-break: F1)",
        "best_model": MODEL_NAMES[best_key],
        "best_model_key": best_key,
        "best_validation_metrics": results[best_key],
        "all_validation_metrics": results,
        "saved_artifacts": {
            "best_model.joblib": "Best pipeline fit on the 80% training split (honest holdout model).",
            "best_model_full.joblib": "Same pipeline refit on 100% of train.csv (no holdout).",
            "preprocessor.joblib": "Fitted preprocessing step from best_model.joblib.",
        },
        "full_refit_seconds": round(full_fit_seconds, 2),
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    all_metrics_payload = {
        "note": "Metrics are from the 20% stratified validation split. test.csv was not used.",
        "threshold": THRESHOLD,
        "validation_rows": int(len(X_val)),
        "models": results,
    }
    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics_payload, f, indent=2)

    print("\n" + "=" * 70)
    print("Model comparison (validation split, threshold = 0.5)")
    print(comparison_df.to_string(index=False))
    print("\nSelected best model:", MODEL_NAMES[best_key])
    print("Saved: models/best_model.joblib, models/best_model_full.joblib, models/preprocessor.joblib")
    print("Saved charts and metrics in:", OUTPUTS_DIR)


if __name__ == "__main__":
    main()
