"""RETRA Phase 3: exploratory baseline models for COD RTO risk (EXPERIMENTAL).

Uses ONLY the Phase 2 prepared files:
  backend/ml/outputs/rto_features.csv
  backend/ml/outputs/rto_target.csv
  backend/ml/outputs/rto_modelling_dataset.csv   (metadata for order_id / placed_date)
  backend/ml/outputs/preparation_summary.json

Chronological partitions (from EVALUATION_PLAN.md):
  train       2019-06-01 .. 2019-06-10   (model fitting ONLY)
  validation  2019-06-11 .. 2019-06-15   (model comparison and threshold exploration)
  holdout     2019-06-16 .. 2019-06-20   (NOT evaluated, NOT used for any decision)
  review      2019-06-21 .. 2019-06-26   (excluded entirely)

Outcome maturity is unverified. Every metric printed here is EXPLORATORY and
must not be read as production performance. No model is connected to the API.

Run from the project root:
    python3 backend/ml/train_baselines.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = BACKEND_DIR / "ml" / "outputs"
DEFAULT_INPUT_DIR = DEFAULT_OUTPUT_DIR

# Fixed before looking at validation results. No tuning was done.
MIN_CATEGORY_COUNT = 20
RANDOM_STATE = 42
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6]
TARGET_RECALLS = [0.5, 0.7, 0.8]
TARGET_PRECISIONS = [0.2, 0.3, 0.4, 0.5]

PARTITIONS = {
    "train": ("2019-06-01", "2019-06-10"),
    "validation": ("2019-06-11", "2019-06-15"),
    "holdout": ("2019-06-16", "2019-06-20"),
    "review": ("2019-06-21", "2019-06-26"),
}
EXPECTED_ROWS = {"train": 2741, "validation": 2716, "holdout": 2312, "review": 809}

NUMERIC_FEATURES = ["order_value", "delivery_charge"]
BINARY_FEATURES = [
    "zero_order_value",
    "delivery_charge_missing",
    "is_cart_order",
    "order_from_promotional_event",
]
CATEGORICAL_FEATURES = ["order_type", "order_source", "district"]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Map categories seen fewer than `min_count` times (in TRAIN) to "Other".

    Fitted only on the training rows. Values unseen in training also map to
    "Other" at transform time.
    """

    def __init__(self, min_count: int = MIN_CATEGORY_COUNT, other_label: str = "Other"):
        self.min_count = min_count
        self.other_label = other_label

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.columns_ = list(frame.columns)
        self.keep_ = {}
        for column in self.columns_:
            counts = frame[column].fillna("Missing").astype(str).value_counts()
            keep = set(counts[counts >= self.min_count].index)
            # Always keep the existing unknown buckets in their own group.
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


def load_and_verify(input_dir: Path) -> tuple[pd.DataFrame, dict]:
    summary = json.loads((input_dir / "preparation_summary.json").read_text(encoding="utf-8"))
    dataset = pd.read_csv(input_dir / "rto_modelling_dataset.csv")
    features = pd.read_csv(input_dir / "rto_features.csv")
    target = pd.read_csv(input_dir / "rto_target.csv")

    require(list(features.columns) == summary["feature_columns"], "Feature columns differ from preparation summary")
    require(len(features) == len(target) == len(dataset), "Feature/target/dataset row counts differ")
    require(dataset["order_id"].is_unique and target["order_id"].is_unique, "Duplicate order_id")
    require(
        (dataset["order_id"].to_numpy() == target["order_id"].to_numpy()).all(),
        "Dataset and target order_id order differs",
    )
    require("is_rto" not in features.columns, "Target column present in features")
    require(
        not {"order_id", "user_id", "placed_at", "placed_date"} & set(features.columns),
        "Identifier or date column present in features",
    )
    # Verify feature rows match the modelling dataset order_id by order_id and target values match.
    merged = dataset[["order_id", "placed_date", "late_period_unverified", "is_rto"]].merge(
        target, on="order_id", suffixes=("_dataset", "_target"), validate="one_to_one"
    )
    require(len(merged) == len(dataset), "order_id alignment failed")
    require((merged["is_rto_dataset"] == merged["is_rto_target"]).all(), "Target mismatch between dataset and target file")
    require(len(merged) == len(features), "Feature count mismatch")
    require(
        "placed_date" in dataset.columns and pd.to_datetime(dataset["placed_date"], errors="coerce").notna().all(),
        "Split metadata (placed_date) is missing or invalid",
    )

    # Feature matrix rows must correspond to dataset rows in the same order; verify by
    # recomputing a deterministic checksum over the feature values of both files.
    left = features.astype("string").fillna("<NA>").agg("|".join, axis=1).to_numpy()
    right = dataset[features.columns].astype("string").fillna("<NA>").agg("|".join, axis=1).to_numpy()
    require((left == right).all(), "rto_features.csv rows do not align with rto_modelling_dataset.csv")

    # Partition counts using dates only (no target/performance inspection on excluded periods).
    placed_date = pd.to_datetime(dataset["placed_date"]).dt.strftime("%Y-%m-%d")
    for name, (start, end) in PARTITIONS.items():
        count = int(((placed_date >= start) & (placed_date <= end)).sum())
        require(count == EXPECTED_ROWS[name], f"Partition {name} has {count} rows, expected {EXPECTED_ROWS[name]}")
    covered = sum(EXPECTED_ROWS.values())
    require(covered == len(dataset), "Partitions do not cover all rows exactly once")
    require((dataset["late_period_unverified"] == (placed_date >= "2019-06-21").astype(int)).all(), "Review flag mismatch")

    return dataset, summary


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("rare_grouper", RareCategoryGrouper(min_count=MIN_CATEGORY_COUNT)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def model_specs() -> dict:
    return {
        "logistic_regression": {
            "display_name": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "config": {
                "solver": "lbfgs (default)",
                "C": 1.0,
                "class_weight": None,
                "max_iter": 2000,
                "random_state": RANDOM_STATE,
            },
        },
        "random_forest": {
            "display_name": "Random Forest",
            "estimator": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
            "config": {
                "n_estimators": 300,
                "criterion": "gini (default)",
                "max_depth": None,
                "min_samples_leaf": 1,
                "class_weight": None,
                "random_state": RANDOM_STATE,
            },
        },
        "gradient_boosting": {
            "display_name": "Gradient Boosting (scikit-learn)",
            "estimator": GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE
            ),
            "config": {
                "library": "scikit-learn 1.10.0 (xgboost/lightgbm not installed)",
                "n_estimators": 200,
                "learning_rate": 0.05,
                "max_depth": 3,
                "random_state": RANDOM_STATE,
            },
        },
    }


def build_pipeline(estimator) -> Pipeline:
    return Pipeline([("preprocessor", make_preprocessor()), ("model", estimator)])


def threshold_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "flagged": int(pred.sum()),
        "flagged_share": float(pred.mean()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate(y_true: np.ndarray, scores: np.ndarray) -> dict:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # Precision at required recall levels: best precision achieved with recall >= target.
    at_recall = {}
    for target in TARGET_RECALLS:
        mask = recall[:-1] >= target
        if mask.any():
            best = float(precision[:-1][mask].max())
            best_threshold = float(thresholds[mask][np.argmax(precision[:-1][mask])])
            at_recall[str(target)] = {"precision": best, "threshold": best_threshold}
        else:
            at_recall[str(target)] = None
    at_precision = {}
    for target in TARGET_PRECISIONS:
        mask = precision[:-1] >= target
        if mask.any():
            best = float(recall[:-1][mask].max())
            best_threshold = float(thresholds[mask][np.argmax(recall[:-1][mask])])
            at_precision[str(target)] = {"recall": best, "threshold": best_threshold}
        else:
            at_precision[str(target)] = None

    # Sample the PR curve at a fixed recall grid for the report / JSON.
    recall_grid = np.linspace(0.0, 1.0, 11)
    curve = []
    for target_recall in recall_grid:
        index = int(np.argmin(np.abs(recall[:-1] - target_recall)))
        curve.append(
            {
                "recall": round(float(recall[index]), 4),
                "precision": round(float(precision[index]), 4),
                "threshold": round(float(thresholds[index]), 4),
            }
        )

    return {
        "rows": int(len(y_true)),
        "positives": int(y_true.sum()),
        "negatives": int((y_true == 0).sum()),
        "positive_rate": float(y_true.mean()),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "threshold_metrics": {str(t): threshold_metrics(y_true, scores, t) for t in THRESHOLDS},
        "precision_at_recall": at_recall,
        "recall_at_precision": at_precision,
        "precision_recall_curve_sampled": curve,
        "score_summary": {
            "min": float(scores.min()),
            "median": float(np.median(scores)),
            "mean": float(scores.mean()),
            "max": float(scores.max()),
        },
    }


def feature_importance(pipeline: Pipeline, model_key: str) -> list[dict]:
    names = [str(name) for name in pipeline.named_steps["preprocessor"].get_feature_names_out()]
    model = pipeline.named_steps["model"]
    if model_key == "logistic_regression":
        values = model.coef_[0]
        signed = True
    else:
        values = model.feature_importances_
        signed = False
    order = np.argsort(-np.abs(values))[:20]
    if signed:
        return [{"feature": names[i], "coefficient_log_odds": float(values[i])} for i in order]
    return [{"feature": names[i], "importance": float(values[i])} for i in order]


def drift_analysis(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    def share(series: pd.Series) -> dict:
        return {str(k): float(v) for k, v in series.astype(str).value_counts(normalize=True).items()}

    def tvd(left: dict, right: dict) -> float:
        keys = set(left) | set(right)
        return float(0.5 * sum(abs(left.get(k, 0.0) - right.get(k, 0.0)) for k in keys))

    numeric = {}
    for column in ["order_value", "delivery_charge"]:
        numeric[column] = {
            "train": {
                "mean": float(train_df[column].mean()),
                "median": float(train_df[column].median()),
                "p95": float(train_df[column].quantile(0.95)),
                "missing": int(train_df[column].isna().sum()),
            },
            "validation": {
                "mean": float(val_df[column].mean()),
                "median": float(val_df[column].median()),
                "p95": float(val_df[column].quantile(0.95)),
                "missing": int(val_df[column].isna().sum()),
            },
        }

    categorical = {}
    for column in CATEGORICAL_FEATURES:
        left, right = share(train_df[column]), share(val_df[column])
        categorical[column] = {
            "train_top": dict(sorted(left.items(), key=lambda kv: -kv[1])[:8]),
            "validation_top": dict(sorted(right.items(), key=lambda kv: -kv[1])[:8]),
            "total_variation_distance": tvd(left, right),
        }

    binary = {}
    for column in BINARY_FEATURES:
        binary[column] = {
            "train_share_1": float(train_df[column].mean()),
            "validation_share_1": float(val_df[column].mean()),
        }

    # Relationship with the target in each period.
    def rate_table(df: pd.DataFrame, column: str, top_n: int = 8) -> dict:
        grouped = (
            pd.DataFrame({"value": df[column].astype(str).fillna("Missing"), "target": df["is_rto"].values})
            .groupby("value")
            .agg(rows=("target", "size"), rto_rate=("target", "mean"))
            .sort_values("rows", ascending=False)
            .head(top_n)
        )
        return {str(index): {"rows": int(row["rows"]), "rto_rate": float(row["rto_rate"])} for index, row in grouped.iterrows()}

    target_relationship = {
        "overall_rto_rate": {"train": float(train_df["is_rto"].mean()), "validation": float(val_df["is_rto"].mean())},
        "district": {"train": rate_table(train_df, "district"), "validation": rate_table(val_df, "district")},
        "order_type": {"train": rate_table(train_df, "order_type"), "validation": rate_table(val_df, "order_type")},
        "order_source": {"train": rate_table(train_df, "order_source"), "validation": rate_table(val_df, "order_source")},
        "zero_order_value": {"train": rate_table(train_df, "zero_order_value"), "validation": rate_table(val_df, "zero_order_value")},
        "is_cart_order": {"train": rate_table(train_df, "is_cart_order"), "validation": rate_table(val_df, "is_cart_order")},
        "order_from_promotional_event": {
            "train": rate_table(train_df, "order_from_promotional_event"),
            "validation": rate_table(val_df, "order_from_promotional_event"),
        },
    }
    return {
        "numeric": numeric,
        "categorical": categorical,
        "binary": binary,
        "target_relationship": target_relationship,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    dataset, summary = load_and_verify(args.input_dir)
    feature_columns = list(summary["feature_columns"])
    dataset["placed_date"] = pd.to_datetime(dataset["placed_date"]).dt.strftime("%Y-%m-%d")

    train_start, train_end = PARTITIONS["train"]
    val_start, val_end = PARTITIONS["validation"]
    train_full = dataset[(dataset["placed_date"] >= train_start) & (dataset["placed_date"] <= train_end)].reset_index(drop=True)
    val_full = dataset[(dataset["placed_date"] >= val_start) & (dataset["placed_date"] <= val_end)].reset_index(drop=True)

    # Holdout and review rows are deliberately NOT passed to any model or metric.
    # Only metadata counts were checked in load_and_verify().
    X_train = train_full[feature_columns]
    y_train = train_full["is_rto"].to_numpy()
    X_val = val_full[feature_columns]
    y_val = val_full["is_rto"].to_numpy()

    require(len(X_train) == EXPECTED_ROWS["train"] and len(X_val) == EXPECTED_ROWS["validation"], "Unexpected split size")
    require("is_rto" not in feature_columns, "Target in feature list")

    output_dir = args.output_dir
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    importance = {}
    prediction_frame = pd.DataFrame(
        {"order_id": val_full["order_id"], "placed_date": val_full["placed_date"], "is_rto": y_val}
    )

    for key, spec in model_specs().items():
        pipeline = build_pipeline(spec["estimator"])
        pipeline.fit(X_train, y_train)
        train_scores = pipeline.predict_proba(X_train)[:, 1]
        val_scores = pipeline.predict_proba(X_val)[:, 1]

        results[key] = {
            "display_name": spec["display_name"],
            "config": spec["config"],
            "train": evaluate(y_train, train_scores),
            "validation": evaluate(y_val, val_scores),
        }
        importance[key] = feature_importance(pipeline, key)
        prediction_frame[f"score_{key}"] = val_scores
        joblib.dump(pipeline, models_dir / f"{key}.joblib")

    drift = drift_analysis(train_full, val_full)

    # Does validation risk follow the falling daily RTO rate? Uses validation rows only.
    daily = []
    for date, group in prediction_frame.groupby("placed_date"):
        row = {"placed_date": date, "rows": int(len(group)), "actual_rto_rate": float(group["is_rto"].mean())}
        for key in results:
            row[f"mean_score_{key}"] = float(group[f"score_{key}"].mean())
        daily.append(row)

    # Thresholds needed for report tables (computed from validation only).
    validation_scores = {key: prediction_frame[f"score_{key}"].to_numpy() for key in results}
    result_payload = {
        "status": "EXPLORATORY — outcome maturity unverified; not production performance",
        "input_files": [
            "backend/ml/outputs/rto_features.csv",
            "backend/ml/outputs/rto_target.csv",
            "backend/ml/outputs/rto_modelling_dataset.csv",
            "backend/ml/outputs/preparation_summary.json",
        ],
        "no_model_trained_on": ["holdout 2019-06-16..2019-06-20", "review 2019-06-21..2019-06-26"],
        "partitions": {
            "train": {"dates": [train_start, train_end], "rows": int(len(train_full)), "rto_yes": int(y_train.sum()), "rto_rate": float(y_train.mean())},
            "validation": {"dates": [val_start, val_end], "rows": int(len(val_full)), "rto_yes": int(y_val.sum()), "rto_rate": float(y_val.mean())},
            "holdout_excluded_rows": EXPECTED_ROWS["holdout"],
            "review_excluded_rows": EXPECTED_ROWS["review"],
        },
        "preprocessing": {
            "fitted_on": "training rows only (inside sklearn Pipeline)",
            "numeric": f"{NUMERIC_FEATURES}: median imputation + StandardScaler",
            "binary": f"{BINARY_FEATURES}: passthrough",
            "categorical": f"{CATEGORICAL_FEATURES}: RareCategoryGrouper(min_count={MIN_CATEGORY_COUNT}, fitted on train) + OneHotEncoder(handle_unknown='ignore')",
            "resampling": "none",
        },
        "models": results,
        "feature_importance": importance,
        "time_drift": drift,
        "validation_daily_scores": daily,
    }
    (output_dir / "model_comparison.json").write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    prediction_frame.to_csv(output_dir / "validation_predictions.csv", index=False)

    # Console summary (validation only; compact).
    print("EXPLORATORY RESULTS ONLY — outcome maturity unverified")
    print(f"Train: {len(train_full)} rows, RTO rate {y_train.mean():.4f} | Validation: {len(val_full)} rows, RTO rate {y_val.mean():.4f}")
    print("Holdout (16-20 June) and review-only (21-26 June) were NOT evaluated.")
    for key, result in results.items():
        tr, va = result["train"], result["validation"]
        print(f"\n{result['display_name']}")
        print(f"  train      PR-AUC={tr['pr_auc']:.4f} ROC-AUC={tr['roc_auc']:.4f}")
        print(f"  validation PR-AUC={va['pr_auc']:.4f} ROC-AUC={va['roc_auc']:.4f}")
        for threshold in THRESHOLDS:
            m = va["threshold_metrics"][str(threshold)]
            print(
                f"    threshold {threshold:.1f}: precision={m['precision']:.3f} recall={m['recall']:.3f} "
                f"f1={m['f1']:.3f} tp={m['confusion_matrix']['tp']} fp={m['confusion_matrix']['fp']} "
                f"fn={m['confusion_matrix']['fn']} tn={m['confusion_matrix']['tn']}"
            )
    print(f"\nSaved: {output_dir / 'model_comparison.json'}")
    print(f"Saved: {output_dir / 'validation_predictions.csv'}")
    print(f"Saved models (experimental): {models_dir}")


if __name__ == "__main__":
    main()
