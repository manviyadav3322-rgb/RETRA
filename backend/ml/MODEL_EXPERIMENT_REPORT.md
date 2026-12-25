# RETRA — Phase 3: Exploratory Baseline Modelling Report

> **EXPLORATORY ONLY.** Outcome maturity is unverified. Every metric in this report is an exploratory, provisional number from a short single-month dataset. It is **not** a reliable estimate of real-world performance, **not** production readiness, and **not** a test result. The provisional holdout (16–20 June) was **not** evaluated and the review-only period (21–26 June) was **excluded entirely**. Scores are not calibrated probabilities.

**Script:** `backend/ml/train_baselines.py`
**Outputs:** `backend/ml/outputs/model_comparison.json`, `validation_predictions.csv`, `models/` (experimental joblib pipelines)
**Environment:** pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0. XGBoost, LightGBM and CatBoost were **not installed**, so the gradient boosting model is scikit-learn's `GradientBoostingClassifier`. No packages were installed.

---

## 1. Data verification and partitions

Input files checked before training:

| File | Check |
|---|---|
| `rto_features.csv` | 8,578 rows × 9 feature columns; columns equal `preparation_summary.json`; no `order_id`, `user_id`, `placed_at`, `placed_date`, `late_period_unverified` or `is_rto`. |
| `rto_target.csv` | 8,578 rows; `order_id` unique and in the same order as the dataset; `is_rto` matches the dataset row by row. |
| `rto_modelling_dataset.csv` | `order_id` unique; feature values match `rto_features.csv` row by row; `placed_date` present and valid; `late_period_unverified` matches the date rule. |

Chronological partitions rebuilt from `placed_date` (no random split):

| Partition | Dates | Rows | RTO Yes | RTO No | RTO rate | Use |
|---|---|---:|---:|---:|---:|---|
| **Train** | 1–10 June 2019 | 2,741 | 785 | 1,956 | 28.64% | Fit preprocessing and models only |
| **Validation** | 11–15 June 2019 | 2,716 | 418 | 2,298 | 15.39% | Model comparison and threshold exploration only |
| Provisional holdout | 16–20 June 2019 | 2,312 | — | — | — | **Not evaluated; not inspected for performance; no decisions made from it** |
| Review-only | 21–26 June 2019 | 809 | — | — | — | **Excluded entirely** |

The script asserts the expected row counts for all four partitions from dates only and drops holdout/review rows before any model fitting or scoring. Only train and validation rows enter the pipelines and metrics.

---

## 2. Preprocessing (fitted on training rows only)

One scikit-learn `Pipeline` per model. All learned steps sit inside the pipeline and are fitted on the 2,741 training rows only; they are then applied to validation rows without refitting.

| Feature group | Columns | Steps |
|---|---|---|
| Numeric | `order_value`, `delivery_charge` | `SimpleImputer(strategy="median")` → `StandardScaler` |
| Binary | `zero_order_value`, `delivery_charge_missing`, `is_cart_order`, `order_from_promotional_event` | Passthrough |
| Categorical | `order_type`, `order_source`, `district` | Custom `RareCategoryGrouper(min_count=20)` fitted on training counts (rare/unseen → `Other`; `Unknown`/`unknown` kept) → `OneHotEncoder(handle_unknown="ignore")` |

- The one missing `delivery_charge` row is imputed with the **training median** inside the pipeline; `delivery_charge_missing` stays as a feature.
- No SMOTE, no synthetic rows, no target encoding, no target-derived features, no resampling, no identifier or time features.
- `min_count=20`, model settings and random seed 42 were fixed before looking at validation results. No hyperparameter tuning was performed.

---

## 3. Models and configurations

| Key | Model | Configuration |
|---|---|---|
| `logistic_regression` | Logistic Regression | `solver=lbfgs`, `C=1.0`, `class_weight=None`, `max_iter=2000`, `random_state=42` |
| `random_forest` | Random Forest | `n_estimators=300`, `criterion=gini`, `max_depth=None`, `min_samples_leaf=1`, `class_weight=None`, `random_state=42` |
| `gradient_boosting` | Gradient Boosting (scikit-learn) | `n_estimators=200`, `learning_rate=0.05`, `max_depth=3`, `random_state=42` |

Experimental fitted pipelines are saved in `backend/ml/outputs/models/` (`logistic_regression.joblib`, `random_forest.joblib`, `gradient_boosting.joblib`). They are **not** connected to FastAPI or the frontend.

---

## 4. Results (EXPLORATORY, provisional)

No-skill reference: predicting the positive rate at random gives PR-AUC ≈ positive rate and ROC-AUC = 0.50.
- Train base rate 28.64% → no-skill PR-AUC ≈ 0.286.
- Validation base rate 15.39% → no-skill PR-AUC ≈ 0.154.

### 4.1 Ranking metrics (train vs validation)

| Model | Train PR-AUC | Train ROC-AUC | Validation PR-AUC | Validation ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.4492 | 0.6761 | **0.2347** | 0.6631 |
| Random Forest | 0.9635 | 0.9840 | 0.1952 | 0.5647 |
| Gradient Boosting | 0.5670 | 0.7553 | **0.2433** | **0.6639** |

All validation PR-AUC values are only modestly above the 0.154 no-skill line. ROC-AUC is ~0.66 for Logistic Regression and Gradient Boosting; Random Forest is close to chance (0.565) after a near-perfect training score (0.984) — a clear overfit.

### 4.2 Training metrics (optimistic; shown only to expose overfitting)

At threshold 0.5 (not used for selection):

| Model | Threshold | Precision | Recall | F1 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.5 | 0.597 | 0.090 | 0.157 | 71 | 48 | 714 | 1,908 |
| Random Forest | 0.5 | 0.926 | 0.842 | 0.882 | 661 | 53 | 124 | 1,903 |
| Gradient Boosting | 0.5 | 0.829 | 0.117 | 0.205 | 92 | 19 | 693 | 1,937 |

Random Forest memorised the training rows (PR-AUC 0.96) but collapsed on validation. Train scores always look better than validation scores and are not evidence of real skill.

### 4.3 Validation metrics at several thresholds

| Model | Threshold | Precision | Recall | F1 | TP | FP | FN | TN | Flagged (share) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.2 | 0.183 | 0.890 | 0.304 | 372 | 1,660 | 46 | 638 | 2,032 (74.8%) |
| Logistic Regression | 0.3 | 0.217 | 0.754 | 0.337 | 315 | 1,134 | 103 | 1,164 | 1,449 (53.4%) |
| Logistic Regression | 0.4 | 0.224 | 0.187 | 0.204 | 78 | 270 | 340 | 2,028 | 348 (12.8%) |
| Logistic Regression | 0.5 | 0.271 | 0.084 | 0.128 | 35 | 94 | 383 | 2,204 | 129 (4.7%) |
| Logistic Regression | 0.6 | 0.333 | 0.038 | 0.069 | 16 | 32 | 402 | 2,266 | 48 (1.8%) |
| Random Forest | 0.2 | 0.181 | 0.632 | 0.281 | 264 | 1,196 | 154 | 1,102 | 1,460 (53.8%) |
| Random Forest | 0.3 | 0.186 | 0.507 | 0.272 | 212 | 928 | 206 | 1,370 | 1,140 (42.0%) |
| Random Forest | 0.4 | 0.180 | 0.366 | 0.242 | 153 | 695 | 265 | 1,603 | 848 (31.2%) |
| Random Forest | 0.5 | 0.178 | 0.289 | 0.220 | 121 | 559 | 297 | 1,739 | 680 (25.0%) |
| Random Forest | 0.6 | 0.202 | 0.244 | 0.221 | 102 | 402 | 316 | 1,896 | 504 (18.6%) |
| Gradient Boosting | 0.2 | 0.176 | 0.911 | 0.295 | 381 | 1,785 | 37 | 513 | 2,166 (79.8%) |
| Gradient Boosting | 0.3 | 0.224 | 0.684 | 0.337 | 286 | 992 | 132 | 1,306 | 1,278 (47.1%) |
| Gradient Boosting | 0.4 | 0.293 | 0.409 | 0.341 | 171 | 413 | 247 | 1,885 | 584 (21.5%) |
| Gradient Boosting | 0.5 | 0.272 | 0.067 | 0.107 | 28 | 75 | 390 | 2,223 | 103 (3.8%) |
| Gradient Boosting | 0.6 | 0.264 | 0.045 | 0.078 | 19 | 53 | 399 | 2,245 | 72 (2.7%) |

Note the sharp drop between 0.3 and 0.5 for both Logistic Regression and Gradient Boosting. That happens because the raw scores cluster around 0.25–0.40 (validation median scores: LR 0.316, GBC 0.282, RF 0.230), not because risk suddenly disappears. This is one reason a fixed 0.5 rule is a poor default and the scores must not be read as calibrated probabilities.

### 4.4 Precision–recall curve (validation)

Precision (share of flagged orders that are really RTO) at selected recall levels; curve sampled from `validation_predictions.csv` / `model_comparison.json`:

| Recall level | Logistic Regression | Random Forest | Gradient Boosting |
|---|---:|---:|---:|
| ~0.10 | 0.227 | 0.259 | 0.249 |
| ~0.20 | 0.223 | 0.229 | 0.284 |
| ~0.30 | 0.245 | 0.181 | 0.281 |
| ~0.40 | 0.241 | 0.181 | 0.295 |
| ~0.50 | 0.244 | 0.185 | 0.267 |
| ~0.60 | 0.254 | 0.182 | 0.250 |
| ~0.70 | 0.227 | 0.171 | 0.215 |
| ~0.80 | 0.205 | 0.168 | 0.187 |
| ~0.90 | 0.184 | 0.157 | 0.176 |
| 1.00 | 0.154 (base rate) | 0.154 | 0.154 |

Planning points on validation:

| Model | Precision at recall ≥ 0.5 | at recall ≥ 0.7 | at recall ≥ 0.8 | Recall at precision ≥ 0.2 | at precision ≥ 0.3 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.258 (thr ≈ 0.369) | 0.227 (≈ 0.329) | 0.206 (≈ 0.260) | 0.806 | **0.043** |
| Random Forest | 0.186 | 0.173 | 0.168 | 0.251 | 0.074 |
| Gradient Boosting | **0.276** | 0.215 | 0.184 | 0.754 | 0.249 |

Interpretation: it is easy to flag many orders and get high recall, but precision stays near 18–30%. No model reaches 40% precision on validation. Random Forest's best precision is barely above the base rate.

---

## 5. Best exploratory baseline and why

**Preferred exploratory baseline: Logistic Regression**, with Gradient Boosting a very close second on validation ranking.

- Validation PR-AUC: GBC 0.2433 vs LR 0.2347 (difference ≈ 0.009, small relative to the 418 validation positives and one 5-day period).
- Validation ROC-AUC: GBC 0.6639 vs LR 0.6631 (effectively tied).
- GBC has a clearly better precision at recall ≥ 0.5 (0.276 vs 0.258) and recall at precision ≥ 0.3 (0.25 vs 0.04); LR is less able to reach higher precision.
- LR is far more stable: train–validation PR-AUC drop 0.449 → 0.235 versus GBC 0.567 → 0.243, and it is simpler and easier to interpret (coefficients are readable).
- Random Forest is rejected: severe overfitting (train PR-AUC 0.964, validation 0.195, validation ROC-AUC 0.565 close to chance). Its top feature importance is `order_value` (0.594), which suggests it mostly splits on fine-grained amounts.

Both LR and GBC are **weak exploratory baselines**. Their validation PR-AUC (~0.24) sits only modestly above the 0.154 base rate, and validation ROC-AUC (~0.66) leaves a lot unexplained. Neither is ready for decisions.

Top features (from fitted pipelines, indicative only):
- Logistic Regression (largest standardised log-odds magnitudes): `district_Khulna City`, `district_Noakhali`, `district_Tangail`, `district_Bagerhat`, `district_Dhaka`, `zero_order_value`, `order_source_Other`, `order_source_unknown`. Many of these are small-count districts, so coefficients are unstable.
- Gradient Boosting: `order_value` (0.242), `district_Dhaka` (0.215), `delivery_charge` (0.086), `order_from_promotional_event` (0.047), `order_source_unknown` (0.033), `is_cart_order` (0.031).

---

## 6. Threshold trade-offs (validation only)

- **False negative (FN):** an order that is truly RTO is called safe. The system does nothing, and the seller pays forward shipping, failed delivery and return shipping. Missing RTOs costs direct courier money.
- **False positive (FP):** an order that would be delivered is flagged risky. The seller may make extra calls, delay dispatch, ask for prepayment or cancel a good order. Too many FPs create operational work and lose good sales.
- Because only 15.4% of validation orders are RTO, flagging every order gives 100% recall but only 15.4% precision. Threshold choice is a business trade-off between missed RTOs and wrongly flagged orders, plus review capacity.

Concrete validation trade-offs (exploratory):
- At a **low threshold (~0.2)**: LR catches 89.0% of RTO orders but flags 2,032 of 2,716 orders (74.8%); only 18.3% of flagged orders are real RTO (1,660 false alarms). GBC catches 91.1% and flags 79.8%, with 17.6% precision.
- At a **middle threshold (~0.3)**: LR catches 75.4% (TP 315, FN 103) with 21.7% precision (FP 1,134). GBC catches 68.4% (TP 286, FN 132) with 22.4% precision (FP 992). About 4 in 5 flagged orders would be false alarms.
- At a **higher threshold (~0.4)**: GBC catches 40.9% (TP 171, FN 247) with 29.3% precision (FP 413): fewer false alarms, but 6 in 10 RTO orders are missed. LR at 0.4 catches only 18.7%.
- At **0.5**: recall collapses to 8.4% (LR) and 6.7% (GBC). A fixed 0.5 cut-off would be a poor default here.

No threshold is recommended as "the" operating point. Any choice must follow the seller's cost of a missed RTO vs a false alarm and daily review capacity, and must be re-checked on matured data. The precision–recall curve in `validation_predictions.csv` lets a threshold be chosen for a target recall or target precision without assuming 0.5.

---

## 7. Time-drift investigation (train vs validation)

### 7.1 Prevalence

RTO prevalence falls from **28.64%** (1–10 June, train) to **15.39%** (11–15 June, validation) — a drop of 13.25 percentage points (about 46% relative). This could be label maturity (censoring) and/or a real change in orders. The data cannot separate them.

### 7.2 Feature distribution changes

| Feature | Train | Validation | Change |
|---|---:|---:|---|
| `order_value` mean / median / p95 | 348.9 / 250 / 889 | 343.5 / 221 / 932.5 | Mean similar; median −29; longer upper tail |
| `delivery_charge` mean / median / p95 | 37.32 / 55 / 75 | 35.51 / 35 / 65 | Mean slightly lower; median shifts from 55 to 35 (different mix of charge levels) |
| `district`: Dhaka share | 31.3% | 36.1% | +4.8 pp; TVD 0.147 (largest categorical shift) |
| `district`: Chittagong City share | 2.6% | 4.7% | +2.1 pp |
| `order_type`: normal / express / Unknown | 89.3% / 7.0% / 3.6% | 89.1% / 6.6% / 4.3% | Tiny shift (TVD 0.007) |
| `order_source`: android / mobile-site / desktop / unknown | 88.3% / 7.1% / 2.7% / 1.8% | 88.1% / 6.0% / 3.3% / 2.0% | Tiny shift (TVD 0.013) |
| `zero_order_value` share | 4.09% | 4.60% | +0.5 pp |
| `is_cart_order` share | 39.99% | 41.38% | +1.4 pp |
| `order_from_promotional_event` share | 47.79% | 51.18% | +3.4 pp |

The mix of districts and the delivery-charge mix moved noticeably, while order source and type are stable. No new category appears or disappears silently; validation values outside the training rare-grouping cut-off go to `Other` by design.

### 7.3 Features whose relationship with the target changed

RTO rate by group, train → validation:

| Group | Train rows / RTO | Validation rows / RTO | Change |
|---|---:|---:|---|
| Dhaka | 859 / 40.7% | 980 / 26.7% | −14.0 pp (still highest of the large districts) |
| Gazipur | 119 / 33.6% | 130 / 12.3% | −21.3 pp |
| Chittagong City | 72 / 38.9% | 127 / 10.2% | −28.7 pp |
| Comilla | 70 / 14.3% | 82 / 3.7% | −10.6 pp |
| Mymensingh | — | 62 / 1.6% | very low |
| `order_type` normal | 2,448 / 28.6% | 2,419 / 16.0% | −12.6 pp |
| `order_type` express | 193 / 26.9% | 180 / 11.1% | −15.8 pp |
| `order_type` Unknown | 100 / 33.0% | 117 / 8.5% | **ranking flips** (was higher than normal, now lower) |
| `order_source` android | 2,419 / 27.8% | 2,394 / 15.2% | −12.6 pp |
| `order_source` desktop | 73 / 46.6% | 90 / 18.9% | −27.7 pp (still above android) |
| `order_source` unknown | 50 / 46.0% | 54 / 7.4% | **ranking flips** (was much higher than android, now much lower) |
| `zero_order_value = 1` | 112 / 48.2% | 125 / 22.4% | −25.8 pp (still above non-zero 27.8% → 15.1%) |
| `is_cart_order = 1` | 1,096 / 29.1% | 1,124 / 13.1% | **ranking flips** (≈equal in train; lower than non-cart 17.0% in validation) |
| `order_from_promotional_event = 1` | 1,310 / 30.2% | 1,390 / 16.4% | −13.8 pp (direction same: slightly above non-promo 14.3%) |

Almost every group's RTO rate roughly halves from train to validation, matching the overall prevalence fall. Relative rankings are also unstable: Unknown order type, unknown order source and cart orders flip direction between periods. With only 2,741 and 2,716 rows, small groups move easily, but this is direct evidence that relationships learned on 1–10 June do not transfer cleanly to 11–15 June.

### 7.4 Performance change between periods

| Model | Train PR-AUC → Validation PR-AUC | Train ROC-AUC → Validation ROC-AUC |
|---|---|---|
| Logistic Regression | 0.449 → 0.235 | 0.676 → 0.663 |
| Random Forest | 0.964 → 0.195 | 0.984 → 0.565 |
| Gradient Boosting | 0.567 → 0.243 | 0.755 → 0.664 |

ROC-AUC drops much less than PR-AUC for LR/GBC because PR-AUC is directly affected by the falling prevalence (fewer positives → precision drops). RF collapses on both, showing it learned training-period specifics rather than general patterns.

Daily validation check (mean predicted score vs actual RTO rate):

| Date | Rows | Actual RTO | Mean score LR | Mean score RF | Mean score GBC |
|---|---:|---:|---:|---:|---:|
| 11 June | 493 | 20.5% | 0.293 | 0.291 | 0.288 |
| 12 June | 539 | 17.1% | 0.298 | 0.316 | 0.298 |
| 13 June | 566 | 15.5% | 0.310 | 0.310 | 0.303 |
| 14 June | 514 | 12.3% | 0.295 | 0.315 | 0.292 |
| 15 June | 604 | 12.3% | 0.309 | 0.301 | 0.300 |

Actual RTO falls from 20.5% to 12.3% over the five days while mean predicted scores stay flat around 0.29–0.32. The models do not track the changing period level; that is expected because date is deliberately not a feature, and it confirms the scores are not calibrated risk probabilities.

**Could the models be learning a time-specific pattern?** Yes, and there is direct evidence that period-specific links do not fully transfer. Since date is excluded, any learned pattern is a feature–target relationship that happened to hold on 1–10 June; several such relationships weaken or reverse in 11–15 June (Section 7.3), and Random Forest essentially memorised training rows. At the same time, the large prevalence drop itself may be censoring rather than behaviour change. The experiment cannot tell how much of the performance drop is covariate/target drift vs immature labels. Either way, generalisation from this month is weak.

---

## 8. Limitations from unknown outcome maturity

1. **`No` is not proven delivered.** A `No` can mean "not yet RTO at export time". The prevalence drop from 28.6% to 15.4% is consistent with late labels being immature; if so, validation contains false negatives in the label itself, so precision and recall are both affected in unknown ways.
2. **No trusted test result exists.** The provisional holdout (16–20 June) was deliberately not evaluated; even it could contain immature negatives. No model performance on it is reported here.
3. **Review-only data (21–26 June) excluded** — only 3.3% RTO; using it would understate risk or reflect missing outcomes.
4. **Tiny time-span and sample:** 10 train days + 5 validation days, 2,741 / 2,716 rows, 785 / 418 positives. One unusual day has large influence; uncertainty is wide.
5. **Single month, single market snapshot:** no seasonality, campaign, or weekday stability check is possible.
6. **Scores are not calibrated probabilities.** Mean validation scores stay near 0.30 while actual RTO is 0.154; threshold 0.5 behaves badly. Any score display must be labelled experimental, and any threshold must be chosen operationally and re-checked later.
7. **Drift is large** (Section 7); a model fitted on 1–10 June is not evidence for later periods.
8. **No data-owner confirmation** of extraction date or delivery follow-up window has been received yet.

---

## 9. Is further modelling justified?

**Not on this dataset alone, and not yet.** Current evidence:

- Validation PR-AUC ≈ 0.24 for the best baseline against a 0.154 base rate is a weak signal, and the validation period has unverified labels and strong drift.
- The large gap between training and validation, unstable feature–target relationships, and near-chance Random Forest all point to high risk of fitting noise/time-specific effects.
- Training or tuning more complex models now would mostly optimise around label maturity artefacts and would not produce defensible results.

Recommended order of work:
1. **Resolve outcome maturity first** (data owner: export/extraction date and minimum follow-up window for delivery/RTO outcomes). Without this, even a perfect model cannot be evaluated honestly.
2. If maturity can be confirmed, obtain **more months of matured COD orders** so that a chronological holdout covers more than 5 days and a different period.
3. Then re-run a small baseline comparison (e.g. Logistic Regression and Gradient Boosting) with pre-declared metrics, evaluate the provisional holdout once under the Phase 2 rules, and consider cost-based thresholds using real missed-RTO vs false-alarm costs.
4. Keep all results labelled exploratory until then. Do not connect these models to the API or frontend.

---

## 10. Reproduce

From the project root:

```
python3 backend/ml/train_baselines.py
```

The script verifies order-id alignment between features/target/metadata, asserts the chronological partitions from dates, fits all preprocessing inside training-only pipelines, writes `model_comparison.json` and `validation_predictions.csv`, and saves the experimental models under `backend/ml/outputs/models/`. It never scores or reports metrics on the provisional holdout or review-only rows. Runtime is under one minute on this machine. No extra packages were installed.
