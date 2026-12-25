# RETRA — Phase 4: Model Diagnostics & Experiment Integrity Review

> **EXPLORATORY ONLY.** Outcome maturity is still unverified. Everything below uses the **validation period only (11–15 June 2019, 2,716 rows, 418 RTO / 2,298 non-RTO)**. The provisional holdout (16–20 June) and review-only period (21–26 June) were **not** used. Model scores are **not calibrated probabilities**.
>
> No model was trained, refitted or tuned in this phase. No API or frontend files were changed.

**Diagnostic script:** `backend/ml/diagnose_baselines.py`
**Outputs:** `diagnostics_summary.json`, `daily_validation_diagnostics.csv`, `intervention_analysis.json`, `plots/*.png`
**Reproduce:** `python3 backend/ml/diagnose_baselines.py`

---

## 1. Experiment integrity verification

Every check below was recomputed independently from `rto_features.csv`, `rto_target.csv`, `rto_modelling_dataset.csv`, `validation_predictions.csv`, `model_comparison.json` and the saved pipeline files.

| Check | Result |
|---|---|
| Partition construction | **Pass.** Rebuilt from `placed_date`: train 1–10 June (2,741), validation 11–15 June (2,716), holdout 16–20 June (2,312), review 21–26 June (809). Dates cover all 8,578 rows exactly once. Train dates are only 1–10 June; validation dates are only 11–15 June. |
| Excluded periods | **Pass.** `validation_predictions.csv` has only 11–15 June dates; 0 holdout rows and 0 review rows. Holdout and review were not scored. |
| Feature–target alignment | **Pass.** `order_id` order is identical across dataset, target file, features file and validation predictions. Targets match row by row. Feature rows match the dataset row by row. |
| Identifiers/timestamps in features | **Pass.** Feature list has 9 columns only; overlap with `order_id`, `user_id`, `placed_at`, `placed_date`, `is_rto`, `late_period_unverified` is empty. |
| Saved model predictions | **Pass.** Reloaded the three pipelines and scored validation features again. Scores match `validation_predictions.csv` exactly for Logistic Regression and Gradient Boosting (max abs diff 0.0) and Random Forest (1.1e-16). |
| Preprocessing fit boundaries | **Pass.** For all three pipelines, the learned values equal training-only values: imputer medians `[250.0, 55.0]` = training medians of order_value / delivery_charge (validation medians differ: 221 / 35); scaler means/scales = training means/std; rare-category keep-sets = training counts ≥ 20; one-hot categories = training categories after grouping. No statistic was fitted on validation. |
| Validation influenced training? | **No evidence found.** Training code fits only on the 2,741 train rows. Choices (`min_count=20`, model settings, seed 42) were fixed before validation was scored. Validation was used only to compare models and thresholds. |
| Validation metrics reproduced | **Pass.** From `validation_predictions.csv` alone, PR-AUC and ROC-AUC match `model_comparison.json` to 1e-9 for all three models (LR 0.2347/0.6631; RF 0.1952/0.5647; GBC 0.2433/0.6639). |
| Threshold metrics and confusion matrices | **Pass.** For thresholds 0.2–0.6 on all models: TP+FP+FN+TN = 2,716; TP+FN = 418; flagged = TP+FP; precision, recall and F1 recompute exactly and match the JSON; all counts match. |
| Train metrics reproduced | **Pass.** Scoring the saved pipelines on the training rows again reproduces train PR-AUC/ROC-AUC in the JSON (LR 0.4492/0.6761, RF 0.9635/0.9840, GBC 0.5670/0.7553). |

### Discrepancies found

**1. Saved model files are not portable on their own (artefact packaging issue, not a metric error).**
`train_baselines.py` defines `RareCategoryGrouper` inside the script, so joblib recorded it as `__main__.RareCategoryGrouper`. Loading `backend/ml/outputs/models/*.joblib` from another script fails with `AttributeError: Can't get attribute 'RareCategoryGrouper' on <module '__main__'>` unless a class with that name exists in the loading script's `__main__`. This diagnostics script defines the identical class so the files can be opened. The CSV metrics do **not** depend on the joblib files and reproduced fully. Fix for a later phase: move the class into an importable module (for example `backend/ml/preprocessing.py`) before the next training run; do not retrofit silently.

**2. `delivery_charge_missing` is constant zero in both train and validation.**
The single missing `DeliveryCharge` row is in the review-only period (21 June), so this feature has zero variance in the development data. The imputer median `55.0` is never triggered in train or validation; LR coefficient is exactly 0.0. Not an error, but this feature currently gives the model no information and its treatment is untested on the sample used for modelling.

**3. Categorical coefficient interpretation caveat (not an error).**
`OneHotEncoder` keeps all levels (no dropped reference) together with an intercept and L2 penalty. Categorical coefficients are therefore relative to the regularised model average, not to one clean baseline category. This makes individual categorical coefficient magnitudes less directly interpretable; see Section 4.

**4. Low-cardinality feature overlap between splits (from Phase 2, not leakage).**
Many validation feature rows match training feature patterns (648 of 2,312 at Phase 2 with the full held-out blocks). `order_id` is unique, and there are no duplicate orders. This is expected with 9 low-cardinality features and is not leakage.

Otherwise, **the Phase 3 experiment is technically reproducible and the reported metrics are internally consistent**.

---

## 2. What is causing the weak performance?

| Candidate cause | Evidence | Verdict |
|---|---|---|
| **1. Weak feature signal** | On validation, ROC-AUC ≈ 0.66 and PR-AUC ≈ 0.24 (vs 0.154 base rate). Permutation importance shows only `district` gives a clear lift (ROC-AUC drop 0.18 LR / 0.12 GBC), then `delivery_charge`, `zero_order_value`, `order_value` give small lifts; other features are close to zero. Most feature–target links are weak. | **Yes, a main cause.** |
| **2. Temporal distribution shift** | RTO prevalence 28.64% → 15.39%; Dhaka share 31.3% → 36.1%; delivery-charge median 55 → 35; group RTO rates roughly halve; some rankings flip (unknown order source, Unknown order type, cart orders); daily precision at fixed thresholds falls across validation. | **Yes, clearly present.** |
| **3. Label maturity** | Cannot be measured from the file. A `No` is not proven delivered; late negatives may be immature, which would depress observed prevalence and make labels partly wrong. The sharp drop after 20 June is consistent with censoring, but a real trend cannot be excluded. | **Possibly important; unresolved.** |
| **4. Implementation issues** | Partitions, alignment, fit boundaries, predictions and metrics all reproduce; no leakage found. Only the joblib `__main__` class packaging issue and the constant `delivery_charge_missing` feature were found. Neither explains the weak scores. | **No material cause.** |
| **5. Combination** | Weak signal + shift + unknown maturity explains the picture better than any single cause. The data cannot separate how much comes from shift vs censoring. | **Most likely.** |

---

## 3. Prediction behaviour (Logistic Regression and Gradient Boosting)

### 3.1 Validation score distributions by actual class

| Statistic | LR — RTO (n=418) | LR — non-RTO (n=2,298) | GBC — RTO (n=418) | GBC — non-RTO (n=2,298) |
|---|---:|---:|---:|---:|
| Mean | 0.357 | 0.291 | 0.351 | 0.287 |
| Std | 0.112 | 0.120 | 0.113 | 0.113 |
| Min | 0.057 | 0.030 | 0.078 | 0.057 |
| 5th percentile | 0.171 | 0.112 | 0.173 | 0.129 |
| Median | 0.372 | 0.296 | 0.366 | 0.262 |
| 75th percentile | 0.399 | 0.372 | 0.423 | 0.362 |
| 95th percentile | 0.542 | 0.468 | 0.553 | 0.466 |
| Max | 0.661 | 0.682 | 0.706 | 0.770 |

- **Large overlap.** Both class distributions overlap heavily around 0.25–0.40. Histogram overlap (sum of minimum class densities over 40 bins) is **0.703** for both models (0 = no overlap, 1 = identical distributions).
- **Class medians are close:** LR 0.372 (RTO) vs 0.296 (non-RTO); GBC 0.366 vs 0.262. About **24% of RTO orders** score below the non-RTO median (LR; 28% for GBC), and **28% of non-RTO orders** score above the RTO median (LR; 24% for GBC).
- **Narrow range / concentration:** LR validation IQR is 0.195 (0.200–0.395), GBC 0.166 (0.213–0.379). Both models put almost all orders between roughly 0.1 and 0.55, with a long thin tail; the bulk sits in 0.20–0.40. LR puts 73% of scores in 0.20–0.45; GBC 68%.
- **Scores are not calibrated.** Mean score (LR 0.301, GBC 0.297) is roughly double the actual RTO rate (15.4%). Validation mean scores stay flat across days while actual RTO drops. Do not read a score as a probability.
- **Predicted positive share is very threshold-sensitive.** LR flags 74.8% at threshold 0.2, 53.4% at 0.3, then only 12.8% at 0.4 and 4.7% at 0.5. GBC flags 79.7% at 0.2, 47.1% at 0.3, 21.5% at 0.4, 3.8% at 0.5. The jump between 0.35 and 0.40 (LR 44.7% → 12.8%) is caused by the dense cluster of LR scores just below 0.40, not by a real risk cliff.

![Validation score distributions by class](outputs/plots/score_distributions.png)

### 3.2 Precision–recall curves

![Precision–recall curves](outputs/plots/precision_recall_curves.png)

On validation, precision starts around 0.25–0.30 at useful recall and falls toward the 0.154 base rate as recall approaches 1. Random Forest's curve stays close to the base-rate line. The curves are flat and low: there is a small but real ranking signal, not a strong classifier. No point on any curve reaches 40% precision. The full plotted points are in `model_comparison.json`; curves can be rebuilt from `validation_predictions.csv`.

---

## 4. Temporal instability across validation days

`daily_validation_diagnostics.csv` has all metrics and thresholds per day. All five validation days have 493–604 orders and 63–101 RTO orders; **no day has a very small sample**, although daily precision/recall has noticeable sampling noise (roughly ±5 percentage points at these counts) and only five consecutive days exist, so this does not establish stability over time.

| Date | Orders | RTO count | RTO rate | Mean score LR | Mean score GBC | LR mean score RTO / non-RTO | GBC mean score RTO / non-RTO | ROC-AUC LR | ROC-AUC GBC | PR-AUC LR | PR-AUC GBC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 Jun | 493 | 101 | 20.49% | 0.293 | 0.288 | 0.345 / 0.280 | 0.341 / 0.275 | 0.670 | 0.672 | 0.320 | 0.350 |
| 12 Jun | 539 | 92 | 17.07% | 0.298 | 0.298 | 0.349 / 0.287 | 0.341 / 0.289 | 0.650 | 0.636 | 0.255 | 0.233 |
| 13 Jun | 566 | 88 | 15.55% | 0.310 | 0.303 | 0.373 / 0.298 | 0.364 / 0.292 | 0.682 | 0.673 | 0.271 | 0.281 |
| 14 Jun | 514 | 63 | 12.26% | 0.295 | 0.292 | 0.365 / 0.286 | 0.356 / 0.283 | 0.689 | 0.685 | 0.196 | 0.227 |
| 15 Jun | 604 | 74 | 12.25% | 0.309 | 0.300 | 0.359 / 0.302 | 0.354 / 0.292 | 0.646 | 0.675 | 0.178 | 0.204 |

**Ranking consistency:** both models rank RTO orders above non-RTO orders on **every** validation day (mean score of RTO > non-RTO on all 5 days). Daily ROC-AUC stays in a narrow band: LR 0.646–0.689, GBC 0.636–0.685 — always above chance (0.50), but never strong. So within the validation window the direction of ranking is consistent; the strength of ranking is modest.

**Level drift and fixed thresholds:** the actual RTO rate falls from 20.5% to 12.3% over the five days while mean predicted scores remain flat near 0.29–0.31. PR-AUC falls with prevalence (LR 0.320 → 0.178, GBC 0.350 → 0.204), and precision at a fixed threshold also falls:

| Date | LR precision / recall @ 0.3 | GBC precision / recall @ 0.4 | GBC precision / recall @ 0.3 |
|---|---|---|---|
| 11 Jun | 0.292 / 0.703 | 0.438 / 0.386 | 0.307 / 0.663 |
| 12 Jun | 0.237 / 0.707 | 0.281 / 0.370 | 0.231 / 0.609 |
| 13 Jun | 0.219 / 0.795 | 0.278 / 0.398 | 0.234 / 0.750 |
| 14 Jun | 0.196 / 0.810 | 0.254 / 0.476 | 0.196 / 0.714 |
| 15 Jun | 0.164 / 0.784 | 0.254 / 0.446 | 0.170 / 0.703 |

Recall is fairly stable across the five days (LR @ 0.3: 0.70–0.81; GBC @ 0.3: 0.61–0.75), but precision drops by about 12–18 points as the base rate falls. A fixed threshold therefore produces increasingly many false alarms later in the validation window. (Daily figures are exploratory and noisy; they are not model-selection feedback.)

![Daily actual rate vs mean score](outputs/plots/daily_rates_and_scores.png)
![Daily performance](outputs/plots/daily_performance.png)

---

## 5. Feature diagnostics

### 5.1 Logistic Regression coefficients

Pipeline: 53 features after preprocessing (2 numeric standardised, 4 binary, one-hot categoricals), intercept **−1.204**. Coefficients are log-odds; positive = higher RTO odds. Numeric coefficients are per **1 training standard deviation** (order_value SD ≈ 431; delivery_charge SD ≈ 26.4); categorical coefficients are one-hot levels relative to the regularised model average (all levels kept, L2 penalty, not a clean baseline comparison). **These are associations, not causal effects.**

**Numeric and binary features (all):**

| Feature | Coefficient | Odds ratio per unit | Comment |
|---|---:|---:|---|
| `delivery_charge` | +0.160 | 1.17 per training SD | Higher charge → slightly higher RTO odds in training (train RTO 27.5% for charge 1–25 vs 12.8% for 35–55). Small, stable-ish signal. |
| `zero_order_value` | +1.093 | 2.98 | Zero-value orders had higher RTO in training (48.2% on 112 rows). Validation direction holds (22.4% vs 15.1%) but much weaker in absolute level. |
| `is_cart_order` | +0.142 | 1.15 | Small in training; direction flips in validation (cart orders had lower RTO there). |
| `order_from_promotional_event` | +0.116 | 1.12 | Very small. |
| `order_value` | −0.002 | 1.00 | Effectively negligible per SD on the standardised linear scale. Tree models use it non-linearly instead (see 5.2). |
| `delivery_charge_missing` | 0.000 | 1.00 | Constant zero in train and validation; no information in development data. |

**Strongest categorical coefficients (by magnitude):**

| Feature | Train rows / RTO | Validation rows / RTO | Coefficient | Note |
|---|---:|---:|---:|---|
| `district_Khulna City` | 27 / 51.9% | 22 / 13.6% | +1.192 | Much smaller in validation; unstable |
| `district_Noakhali` | 28 / 3.6% | 26 / 0.0% | −1.179 | Based on very few training rows |
| `district_Tangail` | 41 / 4.9% | 32 / 9.4% | −1.162 | Few rows; validation rate higher than training |
| `district_Bagerhat` | 36 / 5.6% | 19 / 0.0% | −1.130 | Few rows |
| `district_Dhaka` | 859 / 40.7% | 980 / 26.7% | +1.100 | Largest district; signal direction holds in validation |
| `order_source_Other` | rare/grouped | — | −0.926 | Mixed rare labels grouped into `Other`; tiny counts, not a real source effect |
| `order_source_unknown` | 50 / 46.0% | 54 / 7.4% | +0.848 | **Sign misleading for validation**: training high, validation very low (rank flips) |
| `district_Kushtia` | 22 / 9.1% | 38 / 7.9% | −0.786 | Few rows |
| `district_Mymensingh` | 56 / 39.3% | 62 / 1.6% | +0.762 | Strong flip in validation |
| `district_Chittagong City` | 72 / 38.9% | 127 / 10.2% | +0.722 | Direction same, much lower in validation |
| `district_Gazipur` | 119 / 33.6% | 130 / 12.3% | +0.609 | Direction same, lower in validation |

OrderType coefficients are small (`normal` −0.115, `express` +0.030, `Unknown` −0.286); district and zero-value dominate. Rare-district coefficients with only ~20–40 training rows are high-variance and should not be read as reliable district effects. In total, 38 districts had ≥ 20 training rows and stayed as own levels; 30 validation district values were mapped to `Other` (rare in training or unseen). The grouping worked as designed, but it means the model's district signal mostly comes from Dhaka and a handful of larger districts.

### 5.2 Gradient Boosting feature importance

![LR coefficients](outputs/plots/logistic_regression_coefficients.png)
![Gradient Boosting importance](outputs/plots/gradient_boosting_importance.png)

Top impurity-based importances (training fit, sum = 1):

| Feature | Importance |
|---|---:|
| `order_value` | 0.242 |
| `district_Dhaka` | 0.215 |
| `delivery_charge` | 0.086 |
| `order_from_promotional_event` | 0.047 |
| `order_source_unknown` | 0.033 |
| `is_cart_order` | 0.032 |
| `district_Khulna City` | 0.027 |
| `order_source_android` | 0.026 |
| `order_source_desktop` | 0.024 |
| `district_Mymensingh` | 0.021 |
| `zero_order_value` | 0.020 |
| `district_Chittagong City` | 0.019 |
| `district_Dhaka (Outside City)` | 0.018 |

**Limitations of impurity-based importance:**
- It is calculated on the **training fit** and counts how much each feature reduced impurity in the trees; it is not a validation-performance measure.
- It is **biased toward continuous and high-cardinality features**. `order_value` can appear important simply because a tree makes many threshold splits on it, even if its validation value is small. LR's linear coefficient for `order_value` is near zero, and validation permutation importance for `order_value` is small (see below), so its 0.242 should not be read as "order value is the main driver".
- **Correlated features share credit**; no direction (higher/lower risk) is shown.
- It is not evidence of causal effects or of what will matter for future orders.

**Validation permutation importance (diagnostic only; 5 repeats, seed 42, on the 2,716 validation rows):**

| Raw feature | LR: PR-AUC drop | LR: ROC-AUC drop | GBC: PR-AUC drop | GBC: ROC-AUC drop |
|---|---:|---:|---:|---:|
| `district` | 0.081 | 0.176 | 0.057 | 0.117 |
| `delivery_charge` | 0.006 | 0.008 | 0.024 | 0.025 |
| `zero_order_value` | 0.014 | 0.012 | −0.000 | 0.003 |
| `order_value` | −0.001 | −0.002 | 0.012 | 0.011 |
| `order_from_promotional_event` | 0.003 | 0.004 | −0.001 | −0.002 |
| `is_cart_order` | −0.009 | −0.008 | 0.003 | 0.001 |
| `order_type` | 0.002 | 0.004 | 0.002 | 0.002 |
| `order_source` | 0.000 | 0.001 | −0.001 | 0.002 |
| `delivery_charge_missing` | 0.000 | 0.000 | 0.000 | 0.000 |

Permutation drops near zero (or slightly negative) are within noise and mean the feature adds no clear ranking value on validation. `district` is clearly the largest contributor for both models; `delivery_charge` is second for GBC; `zero_order_value` matters a bit for LR. Even the top feature gives only a modest lift. These values are noisy with 418 positives and correlated features, and are for interpretation only, not feature selection.

---

## 6. Business usefulness — illustrative intervention volumes (retrospective)

All numbers below use the 2,716 validation orders (418 RTO = 15.39%). They are **retrospective illustrations**, not proven savings, not an operating recommendation, and not based on matured labels. A "flagged" order would be one a merchant reviews or intervenes on before dispatch.

### 6.1 Volume by score threshold

**Logistic Regression**

| Threshold | Flagged | Share flagged | RTOs among flagged (TP) | False alarms (FP) | Missed RTOs (FN) | Precision | Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 2,032 | 74.8% | 372 | 1,660 | 46 | 0.183 | 0.890 |
| 0.25 | 1,672 | 61.6% | 337 | 1,335 | 81 | 0.202 | 0.806 |
| 0.30 | 1,449 | 53.4% | 315 | 1,134 | 103 | 0.217 | 0.754 |
| 0.35 | 1,214 | 44.7% | 287 | 927 | 131 | 0.236 | 0.687 |
| 0.40 | 348 | 12.8% | 78 | 270 | 340 | 0.224 | 0.187 |
| 0.45 | 168 | 6.2% | 40 | 128 | 378 | 0.238 | 0.096 |
| 0.50 | 129 | 4.7% | 35 | 94 | 383 | 0.271 | 0.084 |

**Gradient Boosting**

| Threshold | Flagged | Share flagged | RTOs among flagged (TP) | False alarms (FP) | Missed RTOs (FN) | Precision | Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 2,166 | 79.7% | 381 | 1,785 | 37 | 0.176 | 0.911 |
| 0.25 | 1,545 | 56.9% | 311 | 1,234 | 107 | 0.201 | 0.744 |
| 0.30 | 1,278 | 47.1% | 286 | 992 | 132 | 0.224 | 0.684 |
| 0.35 | 861 | 31.7% | 222 | 639 | 196 | 0.258 | 0.531 |
| 0.40 | 584 | 21.5% | 171 | 413 | 247 | 0.293 | 0.409 |
| 0.45 | 219 | 8.1% | 58 | 161 | 360 | 0.265 | 0.139 |
| 0.50 | 103 | 3.8% | 28 | 75 | 390 | 0.272 | 0.067 |

### 6.2 If the merchant can review only 5%, 10% or 20% of COD orders

This ranks validation orders by model score and takes the top share (5% = 136 orders, 10% = 272, 20% = 543). It shows the best a fixed review capacity could do retrospectively on this validation period.

| Capacity | Orders flagged | LR: RTOs caught (recall) | LR: false alarms | LR: missed RTOs | LR precision | GBC: RTOs caught (recall) | GBC: false alarms | GBC: missed RTOs | GBC precision |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5%** | 136 | 38 (9.1%) | 98 | 380 | 27.9% | 34 (8.1%) | 102 | 384 | 25.0% |
| **10%** | 272 | 70 (16.7%) | 202 | 348 | 25.7% | 73 (17.5%) | 199 | 345 | 26.8% |
| **20%** | 543 | 136 (32.5%) | 407 | 282 | 25.0% | 157 (37.6%) | 386 | 261 | 28.9% |

**Operational reading (illustrative only):**
- Reviewing 1 in 20 orders (5%) would find only about 34–38 RTO orders out of 418 (≈8–9%), while about 3 in 4 reviewed orders would be false alarms.
- Reviewing 1 in 5 orders (20%) would catch about one third of RTO orders (33–38%); roughly 7 in 10 flagged orders would still be good orders, and about 63–67% of RTO orders would still slip through.
- To catch ~70% of RTO orders, the models would flag 47–53% of all COD orders (GBC threshold 0.30; LR threshold 0.30–0.35), with only ~22–24% precision — around 1,000–1,200 reviews for ~300 RTOs caught. That is unlikely to fit a small manual review team.
- In short, the current signal could at best prioritise a limited number of orders for a low-cost check (for example an extra confirmation call), but it is not accurate enough to block or cancel orders, and the numbers are too fragile and unverified to promise savings.

All threshold and capacity tables are in `intervention_analysis.json`.

---

## 7. Data limitations — what is known, suspected, and unknown

### Established by the CSV (fact)
- 10,000 orders, 8,578 COD (`MPD`/`MPC`), 1,510 RTO (17.60%); dates 1–26 June 2019 only.
- Targets are `Yes`/`No`; no export date, delivery date, attempt date or status date exists.
- The confirmation timestamp is post-placement and chronologically unreliable (77.8% before placement, ~−6 h 01 m cluster from 13 June).
- Prevalence falls: 28.64% (1–10 June), 15.39% (11–15 June), 12.11% (16–20 June), 3.34% (21–26 June). Order volume drops after 20 June.
- `courierService` is 100% missing; 360 zero-value COD orders exist; 316 COD rows lack `OrderType`.
- The single missing `DeliveryCharge` row lies in the review-only period, so that indicator is constant in development data.

### Suggested by model behaviour (not proof)
- Ranking signal is weak and almost entirely driven by district and a handful of other features; PR-AUC ≈ 0.24 vs 0.15 base rate; ROC-AUC ≈ 0.66.
- Relationships with the target weaken or flip between 1–10 June and 11–15 June (unknown source, Unknown order type, cart orders, Mymensingh, Chittagong City). This is consistent with drift and/or label immaturity.
- Validation scores are concentrated and uncalibrated; fixed thresholds lose precision as the base rate falls. Random Forest memorises training rows.
- Small-district coefficients (20–60 rows) are unstable. Neither weak performance nor the observed drift is explained by implementation errors.

### Requires the original data owner (cannot be answered from this workspace)
- When was the dataset exported/extracted?
- What is the minimum follow-up time between order placement and observing the RTO/delivery outcome?
- Does `isRTO = No` mean "confirmed delivered", or can it include orders whose outcome was not yet known at extraction?
- Are the last days (especially 21–26 June, and possibly 16–20 June) fully matured?
- What caused the cluster of confirmation timestamps shifted by about −6 h 01 m from 13 June? (Two exports? Clock/time-zone change?)
- What is the merchant's real cost of a missed RTO vs a false alarm, and how many orders can staff review per day?
- Can more months of matured COD orders be obtained? Is the data source/provenance verified?

---

## 8. Deliverables and reproduction

| Path | Content |
|---|---|
| `backend/ml/diagnose_baselines.py` | Diagnostic and integrity script; does not train or tune models |
| `backend/ml/MODEL_DIAGNOSTICS.md` | This report |
| `backend/ml/outputs/daily_validation_diagnostics.csv` | Per-day counts, RTO rates, scores, ROC-AUC, PR-AUC, precision/recall at 0.2/0.3/0.4 for LR/GBC (plus RF scores/AUC) |
| `backend/ml/outputs/intervention_analysis.json` | Threshold and 5/10/20% capacity tables for LR/GBC |
| `backend/ml/outputs/diagnostics_summary.json` | Integrity checks, score distributions, feature coefficients/importance, permutation importance |
| `backend/ml/outputs/plots/` | `score_distributions.png`, `precision_recall_curves.png`, `daily_rates_and_scores.png`, `daily_performance.png`, `logistic_regression_coefficients.png`, `gradient_boosting_importance.png` |

Existing Phase 1, 2 and 3 outputs and all API/frontend files were left unchanged. To regenerate diagnostics:

```
python3 backend/ml/diagnose_baselines.py
```

No model training, tuning, API change or frontend change was performed. Outcome maturity remains the blocking question before any further modelling.
