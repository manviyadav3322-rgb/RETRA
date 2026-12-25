"""RETRA Phase 4: diagnostics and integrity review of the Phase 3 baselines.

Does NOT train or tune models. It:
- reloads the saved experimental pipelines (with a class shim, see note below),
- verifies alignment, partition boundaries, preprocessing fit values and metrics,
- produces score distributions, daily validation diagnostics, intervention
  volume tables, feature diagnostics and plots.

Note on saved models: train_baselines.py defined ``RareCategoryGrouper`` in the
script's ``__main__`` module, so the joblib files expect ``__main__.RareCategoryGrouper``
when loaded. The identical class is defined here (this file also runs as
``__main__``) so the pickles can be opened for diagnostic inference. The CSV
predictions and metrics can be reproduced without the saved models.

Run from the project root:
    python3 backend/ml/diagnose_baselines.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

BACKEND_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BACKEND_DIR / "ml" / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"

TRAIN_DATES = ("2019-06-01", "2019-06-10")
VALIDATION_DATES = ("2019-06-11", "2019-06-15")
HOLDOUT_DATES = ("2019-06-16", "2019-06-20")
REVIEW_DATES = ("2019-06-21", "2019-06-26")
EXPECTED_ROWS = {"train": 2741, "validation": 2716, "holdout": 2312, "review": 809}
THRESHOLDS = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
THRESHOLDS_REPORTED = [0.2, 0.3, 0.4, 0.5]
CAPACITIES = [0.05, 0.10, 0.20]
MODEL_KEYS = ["logistic_regression", "random_forest", "gradient_boosting"]
FOCUS_MODELS = ["logistic_regression", "gradient_boosting"]


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Must match train_baselines.RareCategoryGrouper for unpickling."""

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


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "flagged": int(pred.sum()),
        "flagged_share": float(pred.mean()),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }


def load_data() -> dict:
    summary = json.loads((OUTPUT_DIR / "preparation_summary.json").read_text(encoding="utf-8"))
    comparison = json.loads((OUTPUT_DIR / "model_comparison.json").read_text(encoding="utf-8"))
    dataset = pd.read_csv(OUTPUT_DIR / "rto_modelling_dataset.csv")
    dataset["placed_date"] = pd.to_datetime(dataset["placed_date"]).dt.strftime("%Y-%m-%d")
    predictions = pd.read_csv(OUTPUT_DIR / "validation_predictions.csv")
    features = pd.read_csv(OUTPUT_DIR / "rto_features.csv")
    target = pd.read_csv(OUTPUT_DIR / "rto_target.csv")

    feature_columns = list(summary["feature_columns"])
    dataset = dataset.sort_values(["placed_at", "order_id"], kind="mergesort").reset_index(drop=True)
    train_full = dataset[(dataset["placed_date"] >= TRAIN_DATES[0]) & (dataset["placed_date"] <= TRAIN_DATES[1])].reset_index(drop=True)
    val_full = dataset[(dataset["placed_date"] >= VALIDATION_DATES[0]) & (dataset["placed_date"] <= VALIDATION_DATES[1])].reset_index(drop=True)
    holdout = dataset[(dataset["placed_date"] >= HOLDOUT_DATES[0]) & (dataset["placed_date"] <= HOLDOUT_DATES[1])]
    review = dataset[(dataset["placed_date"] >= REVIEW_DATES[0]) & (dataset["placed_date"] <= REVIEW_DATES[1])]
    return {
        "summary": summary,
        "comparison": comparison,
        "dataset": dataset,
        "predictions": predictions,
        "features": features,
        "target": target,
        "feature_columns": feature_columns,
        "train": train_full,
        "validation": val_full,
        "holdout": holdout,
        "review": review,
    }


def load_pipelines() -> dict:
    pipelines = {}
    load_errors = {}
    for key in MODEL_KEYS:
        try:
            pipelines[key] = joblib.load(OUTPUT_DIR / "models" / f"{key}.joblib")
        except Exception as exc:  # pragma: no cover - diagnostic path
            load_errors[key] = repr(exc)
    return {"pipelines": pipelines, "load_errors": load_errors}


def integrity_checks(data: dict, loaded: dict) -> dict:
    dataset = data["dataset"]
    validation = data["validation"]
    train = data["train"]
    predictions = data["predictions"]
    comparison = data["comparison"]
    summary = data["summary"]
    feature_columns = data["feature_columns"]
    checks = {}

    # 1. Partitions
    dates = dataset["placed_date"]
    counts = {
        "train": int(len(train)),
        "validation": int(len(validation)),
        "holdout": int(len(data["holdout"])),
        "review": int(len(data["review"])),
    }
    covered = int(
        ((dates >= TRAIN_DATES[0]) & (dates <= TRAIN_DATES[1])).sum()
        + ((dates >= VALIDATION_DATES[0]) & (dates <= VALIDATION_DATES[1])).sum()
        + ((dates >= HOLDOUT_DATES[0]) & (dates <= HOLDOUT_DATES[1])).sum()
        + ((dates >= REVIEW_DATES[0]) & (dates <= REVIEW_DATES[1])).sum()
    )
    checks["partitions"] = {
        "counts": counts,
        "expected": EXPECTED_ROWS,
        "dates_cover_every_row_exactly_once": covered == len(dataset),
        "train_dates": sorted(train["placed_date"].unique().tolist()),
        "validation_dates": sorted(validation["placed_date"].unique().tolist()),
        "no_holdout_in_validation": bool((validation["placed_date"] <= VALIDATION_DATES[1]).all()),
        "no_review_in_validation": bool((validation["placed_date"] <= VALIDATION_DATES[1]).all()),
        "pass": counts == EXPECTED_ROWS and covered == len(dataset),
    }

    # 2. Alignment
    prediction_dates = sorted(predictions["placed_date"].unique().tolist())
    checks["alignment"] = {
        "validation_predictions_rows": int(len(predictions)),
        "prediction_dates": prediction_dates,
        "order_id_same_order_as_validation": bool((predictions["order_id"].to_numpy() == validation["order_id"].to_numpy()).all()),
        "target_matches_validation": bool((predictions["is_rto"].to_numpy() == validation["is_rto"].to_numpy()).all()),
        "target_file_matches_dataset": bool((data["target"]["order_id"].to_numpy() == dataset["order_id"].to_numpy()).all())
        and bool((data["target"]["is_rto"].to_numpy() == dataset["is_rto"].to_numpy()).all()),
        "features_file_matches_dataset": bool((data["features"].columns.tolist() == feature_columns))
        and bool(
            (data["features"].astype("string").fillna("<NA>").agg("|".join, axis=1).to_numpy()
             == dataset[feature_columns].astype("string").fillna("<NA>").agg("|".join, axis=1).to_numpy()).all()
        ),
        "pass": prediction_dates == ["2019-06-11", "2019-06-12", "2019-06-13", "2019-06-14", "2019-06-15"],
    }

    # 3. Identifiers/timestamps not in features
    forbidden = {"order_id", "user_id", "placed_at", "placed_date", "is_rto", "late_period_unverified"}
    checks["no_leaky_feature_columns"] = {
        "feature_columns": feature_columns,
        "overlap_with_forbidden": sorted(set(feature_columns) & forbidden),
        "target_in_features": "is_rto" in feature_columns,
        "pass": len(set(feature_columns) & forbidden) == 0,
    }

    # 4. Saved models load + reproduce predictions
    model_check = {}
    pipelines = loaded["pipelines"]
    model_check["load_errors"] = loaded["load_errors"]
    model_check["artifact_loading_note"] = (
        "Pickles reference __main__.RareCategoryGrouper because the class was defined in the training script. "
        "They load here because an identical class is defined in this script's __main__. "
        "Loading them from another script fails unless RareCategoryGrouper is made importable."
    )
    train_scores_recomputed = {}
    val_scores_recomputed = {}
    for key in MODEL_KEYS:
        if key not in pipelines:
            model_check[key] = {"loaded": False}
            continue
        pipeline = pipelines[key]
        val_scores = pipeline.predict_proba(validation[feature_columns])[:, 1]
        train_scores = pipeline.predict_proba(train[feature_columns])[:, 1]
        val_scores_recomputed[key] = val_scores
        train_scores_recomputed[key] = train_scores
        matches = bool(np.allclose(val_scores, predictions[f"score_{key}"].to_numpy(), atol=1e-9, rtol=0))
        model_check[key] = {
            "loaded": True,
            "saved_validation_scores_reproduce_csv": matches,
            "max_abs_difference": float(np.max(np.abs(val_scores - predictions[f"score_{key}"].to_numpy()))),
        }
    checks["saved_model_predictions"] = model_check

    # 5. Preprocessing fit boundaries: compare learned statistics with TRAIN-only values
    pre_checks = {}
    spec = data["train"]
    for key in MODEL_KEYS:
        if key not in pipelines:
            continue
        pre = pipelines[key].named_steps["preprocessor"]
        num_pipe = pre.named_transformers_["num"]
        imputer = num_pipe.named_steps["imputer"]
        scaler = num_pipe.named_steps["scaler"]
        rare = pre.named_transformers_["cat"].named_steps["rare_grouper"]
        onehot = pre.named_transformers_["cat"].named_steps["onehot"]

        expected_medians = train[feature_columns][["order_value", "delivery_charge"]].median().to_numpy()
        expected_means = train[feature_columns][["order_value", "delivery_charge"]].mean().to_numpy()
        expected_scales = train[feature_columns][["order_value", "delivery_charge"]].std(ddof=0).to_numpy()
        medians_match = bool(np.allclose(imputer.statistics_, expected_medians))
        means_match = bool(np.allclose(scaler.mean_, expected_means))
        scales_match = bool(np.allclose(scaler.scale_, expected_scales))

        rare_match = True
        for column in ["order_type", "order_source", "district"]:
            counts = train[column].fillna("Missing").astype(str).value_counts()
            expected_keep = sorted(set(counts[counts >= rare.min_count].index) | {"Unknown", "unknown"})
            if expected_keep != rare.keep_[column]:
                rare_match = False

        # One-hot categories must equal categories present in training after rare grouping.
        categories_match = True
        for column, saved_categories in zip(["order_type", "order_source", "district"], onehot.categories_):
            values = train[column].fillna("Missing").astype(str)
            values = values.where(values.isin(rare.keep_[column]), rare.other_label)
            if sorted(saved_categories.tolist()) != sorted(values.unique().tolist()):
                categories_match = False

        pre_checks[key] = {
            "imputer_medians": imputer.statistics_.tolist(),
            "train_only_medians": expected_medians.tolist(),
            "imputer_matches_train": medians_match,
            "scaler_means_match_train": means_match,
            "scaler_scales_match_train": scales_match,
            "rare_grouper_matches_train_counts": rare_match,
            "onehot_categories_match_train": categories_match,
            "all_learned_values_match_train": medians_match and means_match and scales_match and rare_match and categories_match,
        }
    checks["preprocessing_fit_on_train_only"] = pre_checks

    # 6. Metric reproduction from validation_predictions.csv (no model needed)
    metric_checks = {}
    y_val = predictions["is_rto"].to_numpy()
    for key in MODEL_KEYS:
        scores = predictions[f"score_{key}"].to_numpy()
        reported = comparison["models"][key]["validation"]
        recomputed = {
            "pr_auc": float(average_precision_score(y_val, scores)),
            "roc_auc": float(roc_auc_score(y_val, scores)),
        }
        pr_match = abs(recomputed["pr_auc"] - reported["pr_auc"]) <= 1e-9
        roc_match = abs(recomputed["roc_auc"] - reported["roc_auc"]) <= 1e-9
        threshold_details = {}
        all_thresholds_match = True
        for threshold in [0.2, 0.3, 0.4, 0.5, 0.6]:
            m = binary_metrics(y_val, scores, threshold)
            rep = reported["threshold_metrics"][str(threshold)]
            arithmetic_ok = (
                m["tp"] + m["fp"] + m["fn"] + m["tn"] == len(y_val)
                and m["tp"] + m["fn"] == int(y_val.sum())
                and m["flagged"] == m["tp"] + m["fp"]
                and abs(m["precision"] - (m["tp"] / m["flagged"] if m["flagged"] else 0.0)) <= 1e-12
                and abs(m["recall"] - (m["tp"] / (m["tp"] + m["fn"]))) <= 1e-12
                and abs(m["f1"] - (2 * m["precision"] * m["recall"] / (m["precision"] + m["recall"]) if (m["precision"] + m["recall"]) else 0.0)) <= 1e-12
            )
            matches_json = (
                m["tp"] == rep["confusion_matrix"]["tp"]
                and m["fp"] == rep["confusion_matrix"]["fp"]
                and m["fn"] == rep["confusion_matrix"]["fn"]
                and m["tn"] == rep["confusion_matrix"]["tn"]
                and abs(m["precision"] - rep["precision"]) <= 1e-9
                and abs(m["recall"] - rep["recall"]) <= 1e-9
                and abs(m["f1"] - rep["f1"]) <= 1e-9
            )
            if not (arithmetic_ok and matches_json):
                all_thresholds_match = False
            threshold_details[str(threshold)] = {
                "arithmetic_consistent": arithmetic_ok,
                "matches_reported": matches_json,
            }
        metric_checks[key] = {
            "pr_auc_recomputed": recomputed["pr_auc"],
            "roc_auc_recomputed": recomputed["roc_auc"],
            "pr_auc_matches": pr_match,
            "roc_auc_matches": roc_match,
            "thresholds": threshold_details,
            "all_thresholds_match_and_consistent": all_thresholds_match,
            "pass": pr_match and roc_match and all_thresholds_match,
        }
    checks["metric_reproduction_validation"] = metric_checks

    # 7. Train metric reproduction from saved pipelines (inference only, no fitting)
    train_metric_checks = {}
    for key, scores in train_scores_recomputed.items():
        reported = comparison["models"][key]["train"]
        train_metric_checks[key] = {
            "pr_auc_recomputed": float(average_precision_score(train["is_rto"].to_numpy(), scores)),
            "roc_auc_recomputed": float(roc_auc_score(train["is_rto"].to_numpy(), scores)),
            "pr_auc_matches": abs(float(average_precision_score(train["is_rto"].to_numpy(), scores)) - reported["pr_auc"]) <= 1e-9,
            "roc_auc_matches": abs(float(roc_auc_score(train["is_rto"].to_numpy(), scores)) - reported["roc_auc"]) <= 1e-9,
        }
    checks["train_metric_reproduction"] = train_metric_checks

    # 8. No holdout / review rows in predictions file
    checks["excluded_periods_not_in_predictions"] = {
        "holdout_rows_in_predictions": int(predictions["placed_date"].between(*HOLDOUT_DATES).sum()),
        "review_rows_in_predictions": int(predictions["placed_date"].between(*REVIEW_DATES).sum()),
        "pass": int(predictions["placed_date"].between(*HOLDOUT_DATES).sum()) == 0
        and int(predictions["placed_date"].between(*REVIEW_DATES).sum()) == 0,
    }

    return {"checks": checks, "train_scores_recomputed": train_scores_recomputed, "val_scores_recomputed": val_scores_recomputed}


def score_distribution_diagnostics(predictions: pd.DataFrame) -> dict:
    y = predictions["is_rto"].to_numpy()
    result = {}
    for key in FOCUS_MODELS:
        scores = predictions[f"score_{key}"].to_numpy()
        entry = {"overall": {}, "rto": {}, "non_rto": {}}
        for label, mask in [("overall", np.ones(len(y), dtype=bool)), ("rto", y == 1), ("non_rto", y == 0)]:
            s = scores[mask]
            entry[label] = {
                "n": int(len(s)),
                "mean": float(s.mean()),
                "std": float(s.std(ddof=0)),
                "min": float(s.min()),
                "p05": float(np.quantile(s, 0.05)),
                "p25": float(np.quantile(s, 0.25)),
                "median": float(np.median(s)),
                "p75": float(np.quantile(s, 0.75)),
                "p95": float(np.quantile(s, 0.95)),
                "max": float(s.max()),
            }
        # Histogram overlap of the two class score distributions (40 bins on [0,1]).
        bins = np.linspace(0, 1, 41)
        h_rto, _ = np.histogram(scores[y == 1], bins=bins, density=False)
        h_non, _ = np.histogram(scores[y == 0], bins=bins, density=False)
        p_rto = h_rto / h_rto.sum()
        p_non = h_non / h_non.sum()
        entry["histogram_overlap_40_bins"] = float(np.minimum(p_rto, p_non).sum())
        entry["roc_auc_as_ranking_probability"] = float(roc_auc_score(y, scores))
        entry["share_scores_0.25_to_0.35"] = float(((scores >= 0.25) & (scores <= 0.35)).mean())
        entry["iqr_width"] = float(entry["overall"]["p75"] - entry["overall"]["p25"])
        entry["predicted_positive_share_by_threshold"] = {
            str(t): float((scores >= t).mean()) for t in THRESHOLDS
        }
        result[key] = entry
    return result


def daily_diagnostics(predictions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for date, group in predictions.groupby("placed_date"):
        y = group["is_rto"].to_numpy()
        row = {
            "placed_date": date,
            "rows": int(len(group)),
            "actual_rto": int(y.sum()),
            "actual_rto_rate": float(y.mean()),
        }
        for key in ["logistic_regression", "random_forest", "gradient_boosting"]:
            scores = group[f"score_{key}"].to_numpy()
            row[f"mean_score_{key}"] = float(scores.mean())
            row[f"roc_auc_{key}"] = float(roc_auc_score(y, scores)) if 0 < y.sum() < len(y) else np.nan
            row[f"pr_auc_{key}"] = float(average_precision_score(y, scores)) if 0 < y.sum() < len(y) else np.nan
        for key in FOCUS_MODELS:
            scores = group[f"score_{key}"].to_numpy()
            row[f"mean_score_rto_{key}"] = float(scores[y == 1].mean()) if (y == 1).any() else np.nan
            row[f"mean_score_nonrto_{key}"] = float(scores[y == 0].mean()) if (y == 0).any() else np.nan
            for threshold in [0.2, 0.3, 0.4]:
                m = binary_metrics(y, scores, threshold)
                row[f"flagged_{key}_at_{threshold}"] = m["flagged"]
                row[f"precision_{key}_at_{threshold}"] = m["precision"]
                row[f"recall_{key}_at_{threshold}"] = m["recall"]
        rows.append(row)
    daily = pd.DataFrame(rows).sort_values("placed_date").reset_index(drop=True)

    summary = {}
    for key in FOCUS_MODELS:
        aucs = daily[f"roc_auc_{key}"]
        summary[key] = {
            "roc_auc_by_day": {row["placed_date"]: round(float(row[f"roc_auc_{key}"]), 4) for _, row in daily.iterrows()},
            "pr_auc_by_day": {row["placed_date"]: round(float(row[f"pr_auc_{key}"]), 4) for _, row in daily.iterrows()},
            "roc_auc_min": float(aucs.min()),
            "roc_auc_max": float(aucs.max()),
            "days_above_chance": int((aucs > 0.5).sum()),
            "total_days": int(len(daily)),
            "mean_score_rto_above_nonrto_all_days": bool(
                all(
                    row[f"mean_score_rto_{key}"] > row[f"mean_score_nonrto_{key}"]
                    for _, row in daily.iterrows()
                )
            ),
        }
    small_days = daily[daily["actual_rto"] < 30][["placed_date", "rows", "actual_rto"]].to_dict(orient="records")
    summary["small_sample_note"] = {
        "days_with_fewer_than_30_rto_positives": small_days,
        "min_orders_per_day": int(daily["rows"].min()),
        "max_orders_per_day": int(daily["rows"].max()),
        "min_rto_positives_per_day": int(daily["actual_rto"].min()),
        "max_rto_positives_per_day": int(daily["actual_rto"].max()),
    }
    return daily, summary


def feature_diagnostics(data: dict, loaded: dict) -> dict:
    pipelines = loaded["pipelines"]
    model_key = "logistic_regression"
    result = {}
    if model_key in pipelines:
        pipe = pipelines[model_key]
        pre = pipe.named_steps["preprocessor"]
        names = [str(n) for n in pre.get_feature_names_out()]
        coefs = pipe.named_steps["model"].coef_[0]
        order = np.argsort(-np.abs(coefs))
        result["logistic_regression_coefficients"] = {
            "note": (
                "Numeric features are standardised on training rows, so their coefficients are log-odds per 1 training SD. "
                "One-hot categorical columns are all included (no dropped reference level) with an intercept and L2 penalty, "
                "so categorical coefficients are relative to the regularised model average, not to one clean baseline category. "
                "Positive = higher RTO odds; negative = lower RTO odds. Not causal."
            ),
            "n_features_after_encoding": len(names),
            "intercept": float(pipe.named_steps["model"].intercept_[0]),
            "all": [
                {"feature": names[i], "coefficient": float(coefs[i]), "odds_ratio_per_unit": float(np.exp(coefs[i]))}
                for i in order
            ],
            "numeric_and_binary": [
                {"feature": names[i], "coefficient": float(coefs[i]), "odds_ratio_per_unit": float(np.exp(coefs[i]))}
                for i in range(len(names))
                if names[i].startswith(("num__", "bin__"))
            ],
        }
    gbc_key = "gradient_boosting"
    if gbc_key in pipelines:
        pipe = pipelines[gbc_key]
        pre = pipe.named_steps["preprocessor"]
        names = [str(n) for n in pre.get_feature_names_out()]
        imp = pipe.named_steps["model"].feature_importances_
        order = np.argsort(-imp)
        result["gradient_boosting_importance"] = {
            "note": (
                "Impurity-based importance from the training fit. Biased toward high-cardinality and continuous features "
                "(every split on order_value adds importance), computed on training data only, gives no direction, and "
                "is not evidence of causal or validation-period usefulness."
            ),
            "top_20": [{"feature": names[i], "importance": float(imp[i])} for i in order[:20]],
            "all": [{"feature": names[i], "importance": float(imp[i])} for i in order],
        }

    # Validation permutation importance (diagnostic only; no model fitting).
    validation = data["validation"]
    y_val = validation["is_rto"].to_numpy()
    feature_columns = data["feature_columns"]
    perm = {}
    for key in FOCUS_MODELS:
        if key not in pipelines:
            continue
        pipe = pipelines[key]
        X_val = validation[feature_columns]
        entry = {}
        for metric in ["average_precision", "roc_auc"]:
            r = permutation_importance(
                pipe,
                X_val,
                y_val,
                scoring=metric,
                n_repeats=5,
                random_state=42,
                n_jobs=1,
            )
            order = np.argsort(-r.importances_mean)
            entry[metric] = [
                {
                    "feature": feature_columns[i],
                    "importance_mean": float(r.importances_mean[i]),
                    "importance_std": float(r.importances_std[i]),
                }
                for i in order
            ]
        perm[key] = entry
    result["validation_permutation_importance"] = {
        "note": (
            "Permutation importance measured on the 2,716 validation rows (5 repeats, seed 42). "
            "Diagnostic only; uses validation labels for interpretation and is not used for model selection. "
            "High variance is expected with 418 positives and correlated features."
        ),
        "models": perm,
    }
    return result


def intervention_analysis(predictions: pd.DataFrame) -> dict:
    y = predictions["is_rto"].to_numpy()
    total = len(y)
    total_rto = int(y.sum())
    result = {
        "disclaimer": (
            "Retrospective illustration on 2,716 validation rows (11-15 June 2019) only. "
            "Labels are unverified for maturity and this is not evidence of operational savings."
        ),
        "validation_rows": total,
        "validation_rto": total_rto,
        "validation_rto_rate": float(y.mean()),
        "thresholds": {},
        "capacity_scenarios": {},
    }

    for key in FOCUS_MODELS:
        scores = predictions[f"score_{key}"].to_numpy()
        threshold_table = []
        for threshold in THRESHOLDS:
            m = binary_metrics(y, scores, threshold)
            threshold_table.append(
                {
                    "threshold": threshold,
                    "orders_flagged": m["flagged"],
                    "flagged_share": m["flagged_share"],
                    "actual_rto_among_flagged": m["tp"],
                    "false_alarms": m["fp"],
                    "missed_rto": m["fn"],
                    "true_non_rto_not_flagged": m["tn"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                }
            )
        result["thresholds"][key] = threshold_table

        capacity_table = []
        order = np.argsort(-scores, kind="mergesort")  # deterministic tie handling by row order
        ranked_scores = scores[order]
        ranked_y = y[order]
        for share in CAPACITIES:
            k = int(round(share * total))
            flagged_y = ranked_y[:k]
            captured = int(flagged_y.sum())
            cutoff_score = float(ranked_scores[k - 1])
            capacity_table.append(
                {
                    "review_capacity_share": share,
                    "orders_flagged": k,
                    "score_cutoff_min_flagged": cutoff_score,
                    "actual_rto_among_flagged": captured,
                    "false_alarms": int(k - captured),
                    "missed_rto": int(total_rto - captured),
                    "precision": float(captured / k),
                    "recall": float(captured / total_rto),
                }
            )
        result["capacity_scenarios"][key] = capacity_table
    return result


def make_plots(predictions: pd.DataFrame, daily: pd.DataFrame, diagnostics: dict, feature_diag: dict) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    y = predictions["is_rto"].to_numpy()
    colors = {"rto": "#e7aa53", "non_rto": "#8aa4d6"}

    # 1. Score distributions by class
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    bins = np.linspace(0, 1, 41)
    for ax, key, title in zip(
        axes,
        FOCUS_MODELS,
        ["Logistic Regression — validation scores", "Gradient Boosting — validation scores"],
    ):
        scores = predictions[f"score_{key}"].to_numpy()
        ax.hist(scores[y == 0], bins=bins, alpha=0.65, label="Delivered (isRTO = No)", color=colors["non_rto"], density=True)
        ax.hist(scores[y == 1], bins=bins, alpha=0.65, label="RTO (isRTO = Yes)", color=colors["rto"], density=True)
        ax.axvline(np.median(scores[y == 0]), color=colors["non_rto"], linestyle="--", linewidth=1.2)
        ax.axvline(np.median(scores[y == 1]), color=colors["rto"], linestyle="--", linewidth=1.2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Model score (not a calibrated probability)")
        ax.set_ylabel("Density")
        ax.set_xlim(0, 1)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25)
    fig.suptitle("Exploratory validation score distributions (11–15 June 2019; 418 RTO / 2,298 non-RTO)", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "score_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Precision-recall curves
    fig, ax = plt.subplots(figsize=(7, 5.2))
    labels = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest",
        "gradient_boosting": "Gradient Boosting",
    }
    for key in MODEL_KEYS:
        p, r, _ = precision_recall_curve(y, predictions[f"score_{key}"].to_numpy())
        pr_auc = average_precision_score(y, predictions[f"score_{key}"].to_numpy())
        ax.plot(r, p, label=f"{labels[key]} (PR-AUC {pr_auc:.3f})")
    base = y.mean()
    ax.axhline(base, color="grey", linestyle="--", label=f"No-skill baseline ({base:.3f})")
    ax.set_xlabel("Recall (share of RTO orders caught)")
    ax.set_ylabel("Precision (share of flagged orders that are RTO)")
    ax.set_title("Exploratory precision–recall curves — validation (11–15 June 2019)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "precision_recall_curves.png", dpi=150)
    plt.close(fig)

    # 3. Daily actual RTO rate vs mean predicted score
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(daily["placed_date"], daily["actual_rto_rate"], marker="o", color="#e7aa53", label="Actual RTO rate")
    for key, label in [("logistic_regression", "Mean score — Logistic Regression"), ("gradient_boosting", "Mean score — Gradient Boosting")]:
        ax.plot(daily["placed_date"], daily[f"mean_score_{key}"], marker="s", linestyle="--", label=label)
    ax.set_ylabel("Rate / mean score")
    ax.set_xlabel("Validation placement date (2019)")
    ax.set_ylim(0, 0.4)
    ax.set_title("Daily actual RTO rate vs mean predicted score (validation only)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "daily_rates_and_scores.png", dpi=150)
    plt.close(fig)

    # 4. Daily ROC-AUC and threshold precision/recall
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for key, label in [("logistic_regression", "Logistic Regression"), ("gradient_boosting", "Gradient Boosting")]:
        axes[0].plot(daily["placed_date"], daily[f"roc_auc_{key}"], marker="o", label=label)
    axes[0].axhline(0.5, color="grey", linestyle="--", linewidth=1)
    axes[0].set_ylim(0.35, 0.85)
    axes[0].set_title("ROC-AUC by validation day")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    for key, label, threshold in [
        ("logistic_regression", "LR @ 0.3", "0.3"),
        ("gradient_boosting", "GBC @ 0.4", "0.4"),
    ]:
        axes[1].plot(daily["placed_date"], daily[f"precision_{key}_at_{threshold}"], marker="o", label=f"{label} precision")
        axes[1].plot(daily["placed_date"], daily[f"recall_{key}_at_{threshold}"], marker="s", linestyle="--", label=f"{label} recall")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Precision / recall by validation day (selected thresholds)")
    axes[1].set_ylabel("Score")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.set_xlabel("Validation placement date (2019)")
    fig.suptitle("Exploratory daily performance (small daily samples: 63–101 RTO orders per day)", fontsize=11)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "daily_performance.png", dpi=150)
    plt.close(fig)

    # 5. Logistic Regression coefficient plot (top 15 by |coefficient|)
    lr = feature_diag.get("logistic_regression_coefficients")
    if lr:
        top = lr["all"][:15][::-1]
        fig, ax = plt.subplots(figsize=(8.5, 5.4))
        names = [t["feature"].replace("num__", "").replace("bin__", "").replace("cat__", "") for t in top]
        vals = [t["coefficient"] for t in top]
        bar_colors = ["#c0504d" if v > 0 else "#4f81bd" for v in vals]
        ax.barh(names, vals, color=bar_colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Logistic Regression coefficient (log-odds; numeric features scaled)")
        ax.set_title("Top 15 coefficients by magnitude — fitted on 1–10 June only")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "logistic_regression_coefficients.png", dpi=150)
        plt.close(fig)

    # 6. Gradient Boosting importance plot (top 15 impurity importance)
    gb = feature_diag.get("gradient_boosting_importance")
    if gb:
        top = gb["top_20"][:15][::-1]
        fig, ax = plt.subplots(figsize=(8.5, 5.4))
        names = [t["feature"].replace("num__", "").replace("bin__", "").replace("cat__", "") for t in top]
        vals = [t["importance"] for t in top]
        ax.barh(names, vals, color="#6a9f58")
        ax.set_xlabel("Impurity-based importance (training fit)")
        ax.set_title("Gradient Boosting top 15 impurity importances — interpret with care")
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "gradient_boosting_importance.png", dpi=150)
        plt.close(fig)


def main() -> None:
    data = load_data()
    loaded = load_pipelines()
    integrity = integrity_checks(data, loaded)

    predictions = data["predictions"]
    distribution = score_distribution_diagnostics(predictions)
    daily, daily_summary = daily_diagnostics(predictions)
    feature_diag = feature_diagnostics(data, loaded)
    intervention = intervention_analysis(predictions)

    daily.to_csv(OUTPUT_DIR / "daily_validation_diagnostics.csv", index=False)
    (OUTPUT_DIR / "intervention_analysis.json").write_text(json.dumps(intervention, indent=2), encoding="utf-8")

    diagnostics_summary = {
        "note": "EXPLORATORY diagnostics on validation (11-15 June 2019) only; holdout and review periods not used.",
        "integrity": integrity["checks"],
        "score_distributions": distribution,
        "daily_summary": daily_summary,
        "feature_diagnostics": feature_diag,
    }
    (OUTPUT_DIR / "diagnostics_summary.json").write_text(json.dumps(diagnostics_summary, indent=2), encoding="utf-8")

    make_plots(predictions, daily, distribution, feature_diag)

    # Console summary
    print("INTEGRITY")
    c = integrity["checks"]
    print(" partitions:", c["partitions"]["pass"], c["partitions"]["counts"])
    print(" alignment:", c["alignment"]["pass"])
    print(" leaky feature columns:", c["no_leaky_feature_columns"]["overlap_with_forbidden"])
    print(" saved model load errors:", list(c["saved_model_predictions"]["load_errors"].keys()))
    for k in MODEL_KEYS:
        print(f" model {k}: csv reproduction={c['saved_model_predictions'].get(k, {}).get('saved_validation_scores_reproduce_csv')} "
              f"metric reproduction={c['metric_reproduction_validation'][k]['pass']}")
    for k, v in c["preprocessing_fit_on_train_only"].items():
        print(f" preprocessing {k}: all train-only = {v['all_learned_values_match_train']}")
    print(" excluded periods absent:", c["excluded_periods_not_in_predictions"]["pass"])
    print("\nDAILY")
    print(daily[["placed_date", "rows", "actual_rto", "actual_rto_rate", "mean_score_logistic_regression", "mean_score_gradient_boosting",
                 "roc_auc_logistic_regression", "roc_auc_gradient_boosting"]].round(4).to_string(index=False))
    print("\nINTERVENTION CAPACITY")
    for key in FOCUS_MODELS:
        for row in intervention["capacity_scenarios"][key]:
            print(key, row)


if __name__ == "__main__":
    main()
