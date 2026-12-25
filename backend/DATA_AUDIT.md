# RTOShield — Dataset Audit Report

**Project:** RTOShield — E-commerce Return Risk Prediction System
**Scope of this report:** Dataset inspection only. No model was trained and no CSV file was changed.
**Data location:** `backend/data/` (unmodified copies of the three files in the supplied ZIP).
**Audit date:** 2026-12-24

---

## 1. File inspection

| File | Rows (data) | Columns | Notes |
|---|---:|---:|---|
| `train.csv` | 200,000 | 16 | Has features, target `returned`, and `order_id` |
| `test.csv` | 50,000 | 15 | Same features and `order_id`, no target |
| `sample_submission.csv` | 50,000 | 2 | Columns `ID`, `returned`; all values are `0` |

### Column data types

| Column | Type | Role | Found in |
|---|---|---|---|
| `customer_age` | int64 | Feature (numeric) | train, test |
| `product_price` | float64 | Feature (numeric) | train, test |
| `discount_percent` | float64 | Feature (numeric) | train, test |
| `product_rating` | float64 | Feature (numeric) | train, test |
| `past_purchase_count` | int64 | Feature (numeric) | train, test |
| `past_return_rate` | float64 | Feature (numeric) | train, test |
| `delivery_delay_days` | float64 | Feature (numeric) | train, test |
| `session_length_minutes` | float64 | Feature (numeric) | train, test |
| `num_product_views` | int64 | Feature (numeric) | train, test |
| `device_type` | string | Feature (categorical) | train, test |
| `product_category` | string | Feature (categorical) | train, test |
| `shipping_method` | string | Feature (categorical) | train, test |
| `payment_method` | string | Feature (categorical) | train, test |
| `used_coupon` | int64 (0/1) | Feature (binary categorical) | train, test |
| `returned` | int64 (0/1) | Target | train only |
| `order_id` | int64 | Identifier | train, test |

### Sample records — `train.csv` (first 3 rows)

| customer_age | product_price | discount_percent | product_rating | past_purchase_count | past_return_rate | delivery_delay_days | session_length_minutes | num_product_views | device_type | product_category | shipping_method | payment_method | used_coupon | returned | order_id |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|---:|
| 25 | 11.67 | 43.56 | 1.93 | 8 | 0.3314 | -0.090 | 3.27 | 26 | tablet | sports | express | paypal | 1 | 0 | 75381 |
| 76 | 31.38 | 66.53 | 0.69 | 9 | 0.1052 | 3.639 | 130.51 | 8 | mobile | electronics | standard | credit_card | 1 | 0 | 65569 |
| 40 | 25.46 | 20.76 | 2.35 | 14 | 0.2367 | 0.294 | 92.78 | -2 | desktop | toys | express | credit_card | 0 | 0 | 163473 |

### Sample records — `test.csv` (first 2 rows)

| customer_age | product_price | discount_percent | product_rating | past_purchase_count | past_return_rate | delivery_delay_days | session_length_minutes | num_product_views | device_type | product_category | shipping_method | payment_method | used_coupon | order_id |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|
| 76 | 27.22 | 33.96 | 3.41 | 8 | 0.3601 | -0.049 | 103.64 | 8 | mobile | electronics | standard | apple_pay | 1 | 38683 |
| 46 | 12.70 | 73.48 | 1.29 | 7 | 0.3519 | 0.194 | 128.87 | 4 | tablet | sports | express | paypal | 0 | 64939 |

### Sample records — `sample_submission.csv` (first 3 rows)

| ID | returned |
|---:|---:|
| 38683 | 0 |
| 64939 | 0 |
| 3954 | 0 |

---

## 2. Do the columns match the feature description?

**Yes, all 14 expected features exist, plus the target and one extra ID column.**

Discrepancies and notes:

1. **`order_id` is not in the supplied feature description.** It is an extra column. It is a row identifier, not a feature.
2. **`used_coupon` is stored as integer `0/1`, not as text.** This is fine. It is already binary encoded.
3. **Column order differs from the feature list.** `order_id` is the last column in `train.csv` and `test.csv`. `returned` is second-to-last in `train.csv`.
4. **Expected non-integer values in integer-like fields.** `product_rating`, `delivery_delay_days`, `session_length_minutes`, `product_price`, `discount_percent`, and `past_return_rate` are all continuous decimals. Some are negative or outside normal ranges (see Section 3).
5. **`sample_submission.csv` uses `ID`, not `order_id`.** Its values match `test.csv:order_id` row by row.
6. **No rows in `test.csv` are labeled.** The target exists only in `train.csv`.

---

## 3. Data quality: missing values, duplicates, outliers, invalid values

### Missing values
- **None** in `train.csv`, `test.csv`, or `sample_submission.csv` (0 empty cells in all files).

### Duplicates
- **0 full duplicate rows** in train, test, or sample submission.
- **0 duplicate feature rows** in train or test.
- **0 duplicate `order_id` values** in train and test.
- `train` and `test` share **0** `order_id` values.
- The 250,000 IDs form a complete set from 0 to 249,999, split into 200,000 train and 50,000 test. This is a clean random split with no overlap.

### Invalid or suspicious values (train, with test in brackets)

| Check | Train count (%) | Test count (%) | Why it is a problem |
|---|---:|---:|---|
| `product_price <= 0` | 27,285 (13.64%) | 6,844 (13.69%) | Price cannot be zero or negative (min −183.29) |
| `discount_percent < 0` | 1,686 (0.84%) | 426 (0.85%) | Negative discount is not valid (min −7.54) |
| `product_rating < 1` | 14,280 (7.14%) | 3,610 (7.22%) | Typical rating scale is 1–5 (min 0.45) |
| `product_rating > 5` | 3,831 (1.92%) | 972 (1.94%) | Rating above 5 is not valid (max 5.45) |
| `past_return_rate < 0` | 2,220 (1.11%) | 524 (1.05%) | A rate cannot be negative (min −0.061) |
| `delivery_delay_days < 0` | 78,564 (39.28%) | 19,557 (39.11%) | Could mean "early delivery", but the field has decimals from −9.05 to 7.96 |
| `session_length_minutes <= 0` | 1,487 (0.74%) | 383 (0.77%) | A session length cannot be zero or negative (min −11.01) |
| `num_product_views < 0` | 21,443 (10.72%) | 5,488 (10.98%) | A view count cannot be negative (min −5) |
| `customer_age < 18` | 2,109 (1.05%) | 518 (1.04%) | Possible minors (min age 10); may be invalid or acceptable depending on policy |

Other points:
- All continuous values have long decimal parts. This suggests **synthetic or generated data**, not raw order records.
- No zero or near-zero variance columns.
- All categorical levels in `test.csv` also appear in `train.csv`. No unseen categories.
- `past_purchase_count` is between 1 and 26. High counts form a natural long tail, not an error.
- IQR outliers exist only for `product_price` (5.84%), `past_purchase_count` (11.72%), `past_return_rate` (3.63%), and `delivery_delay_days` (4.53%). These are not extreme enough to drop rows for. Some are caused by the invalid values above.
- Train and test distributions are very close (standardized mean difference below 0.01 for every numeric feature). This is good and indicates an IID split.

---

## 4. Target analysis: `returned`

| Class | Meaning | Count | Share |
|---|---|---:|---:|
| 0 | Not returned | 105,081 | 52.54% |
| 1 | Returned | 94,919 | 47.46% |

- The data is **balanced**. The minority class is 47.5%.
- **No class imbalance problem exists.** Do not use SMOTE, oversampling, undersampling, or class weights by default. Re-check after the first baseline model.
- Accuracy alone can be misleading only if the threshold is poor. Use AUC, precision, recall, and F1 as planned.
- The positive class for return risk is **`returned = 1`**.

### Signal strength (important finding)

The features have only **weak relationships** with the target:

| Feature | Correlation with `returned` | Range of return rate across deciles |
|---|---:|---:|
| `used_coupon` | +0.055 | 49.6% (1) vs 44.0% (0) |
| `product_price` | +0.034 | 43.2% to 50.7% |
| `past_return_rate` | +0.018 | 45.0% to 49.1% |
| `discount_percent` | +0.012 | 45.1% to 49.3% |
| `product_rating` | +0.005 | 46.4% to 48.3% |
| `customer_age` | −0.011 | 46.7% to 49.0% |
| `session_length_minutes` | −0.017 | 44.8% to 49.1% |
| `num_product_views` | −0.019 | 45.4% to 50.7% |
| `past_purchase_count` | −0.024 | 45.6% to 51.4% |
| `delivery_delay_days` | −0.032 | 49.8% (≤ −4 days) to 44.3% (> 4 days) |

Categorical return rates:

| Feature | Highest return rate | Lowest return rate |
|---|---|---|
| `device_type` | desktop 51.9% | mobile 45.1% |
| `product_category` | clothing 53.0% | electronics 41.7% |
| `shipping_method` | express 53.2% | same_day 44.3% |
| `payment_method` | apple_pay 52.2% | debit_card 44.2% |

**Expectation:** ROC-AUC will likely be around 0.55–0.65, not 0.9. That is normal for this data. Set this expectation with your team early.

---

## 5. Data leakage check

### `delivery_delay_days`
- **No direct leakage found.** Its correlation with the target is weak (−0.032), and it is present in both train and test. It is not copied from the target.
- **But it has a real availability problem.** In a real system, actual delivery delay is known only **after delivery**. A model that uses it cannot score an order at checkout or before dispatch. If the planned app scores orders before shipping, this feature must not be used.
- **Recommendation:** exclude it from the pre-dispatch prototype model. Later, you can build a separate "post-dispatch" model that uses it and compare results. Do not mix the two use cases.
- Its negative values and decimals also suggest it was generated, not measured.

### `past_return_rate`
- It is intended to be historical. Nothing shows that it includes the current order.
- **Cannot be proven from the CSV alone.** Its correlation with the target is weak (+0.018), which is consistent with a historical feature. Negative values (−0.061 to 0) are impossible for a true rate.
- **Recommendation:** keep it for the prototype, but flag it for verification. Before production, confirm with the data owner that it uses only orders **before** the current order. Compute it from prior orders only.

### Other checks
- `order_id` is a random permutation. It has no target signal and is not a leak. Exclude it as a feature.
- Train and test have no shared IDs and no shared rows.
- No feature is a direct copy or near-copy of `returned`.
- **Customer return vs logistics RTO:** the label `returned` describes a **customer return** (the buyer sends the item back). Logistics RTO (Return to Origin) means the shipment could not be delivered and the courier sends it back. These are different events. The system must not claim to predict RTO from this label. For the prototype, describe the target honestly as "customer return risk". A true RTO label would need delivery-failure data, which this dataset does not have.
- The dataset does not prove any relation to Indian COD orders. Treat it as a synthetic or unidentified dataset. Do not present results as real Indian COD RTO performance.

---

## 6. ID column

- The ID column is **`order_id`**.
- In `test.csv`, the same values appear under **`ID`** in `sample_submission.csv`, in the same row order.
- **Exclude `order_id` from model training.** It is only a lookup key. It carries no business meaning and would encourage overfitting.
- Keep it aside to build the submission: map `order_id` to the submission column `ID`.

---

## 7. Structure and submission format

| Check | Result |
|---|---|
| Feature names match between train and test | Yes (14 features) |
| Column order matches | Yes, except train has `returned` before `order_id` |
| Target column in train | `returned` (0/1 only, no missing) |
| Target column in test | Absent (correct) |
| `sample_submission` columns | `ID`, `returned` |
| `sample_submission.ID` equals `test.order_id` in order | Yes, exact row-by-row match (50,000 rows) |
| No overlap of train and test IDs | Confirmed |
| Submission values | Predicted class labels (0 or 1), integer |

**Correct submission format:** two columns, `ID` and `returned`, with 50,000 rows. `ID` must be copied from `test.csv:order_id`. `returned` must be 0 or 1. If you later want probabilities, do not change the submission columns unless the competition or assignment allows it. The sample shows integer labels, so use 0/1 labels.

---

## 8. Recommended preprocessing

Do not delete rows. The invalid counts are too large, and deleting 13–40% of rows would bias the data. Do not fill or invent missing values; there are none.

1. **Fix impossible values with domain rules** (fit these constants once, apply to train and test the same way):
   - `product_price`: clip to ≥ 0 (or ≥ a small positive value).
   - `discount_percent`: clip to 0–100.
   - `product_rating`: clip to 1–5.
   - `past_return_rate`: clip to 0–1.
   - `session_length_minutes`: clip to ≥ 0.
   - `num_product_views`: clip to ≥ 0.
   - `customer_age`: clip to 18–100, or keep if minors are valid for your business.
   - `delivery_delay_days`: if kept in a later experiment, document negative values as "early delivery" or clip to ≥ 0. It is not in the prototype model.
   - Log the number of changed values.
2. **Optional:** add simple flag columns such as `price_was_invalid` before clipping. This lets the model learn from bad data patterns if they exist. Keep it simple first and test if it helps.
3. **Numeric scaling:** use `StandardScaler` for Logistic Regression. Tree models do not need scaling. Fit scalers on train only, then apply to test.
4. **Categorical encoding:** use `OneHotEncoder(handle_unknown="ignore")` for `device_type`, `product_category`, `shipping_method`, `payment_method`. There are few levels and the train/test level sets match.
5. **`used_coupon`:** keep as 0/1 numeric. No encoding needed.
6. **Pipeline:** put preprocessing and the model in one scikit-learn `Pipeline` / `ColumnTransformer`. This prevents fitting on test data and prevents mistakes.
7. **Leakage rule:** do all fitting (medians, scalers, encoders) on training folds only.

---

## 9. Three classification models to compare

| Model | Why use it |
|---|---|
| **Logistic Regression** | Simple, fast, explainable baseline. Shows what a linear model can do. |
| **Random Forest** | Handles non-linear patterns and feature interactions. Robust to outliers and needs little tuning. |
| **Gradient Boosting** | Usually strong on tabular data. Use `HistGradientBoostingClassifier` for speed; `GradientBoostingClassifier` is also fine. |

- The dataset is balanced, so start with default class settings. Test `class_weight="balanced"` only if recall is too low.
- Do not tune heavily before you have a baseline. First report a simple comparison table.
- Because the signal is weak, a complex model may barely beat Logistic Regression. That is a useful result, not a failure.

---

## 10. Validation strategy and metrics

### Validation
- Use **Stratified 5-Fold Cross-Validation** on `train.csv`. It keeps the 47/53 target ratio in every fold.
- Report mean and standard deviation of each metric across folds.
- Use `test.csv` only for the final prediction. Never tune on it.
- Do not use a random split without stratification.
- Optional sanity check: compare train and validation scores to spot overfitting.

### Metrics (in priority order)
1. **ROC-AUC** — main ranking quality metric. Threshold-independent.
2. **Recall for `returned = 1`** — share of real returns caught. Important because missed returns cost money.
3. **Precision for `returned = 1`** — share of flagged orders that actually return. Important because too many false alarms annoy customers.
4. **F1-score** — balance of precision and recall.
5. **Confusion matrix** — inspect with a chosen threshold.
6. **PR-AUC** — optional extra, useful when precision/recall matter more than overall ranking.

- Choose a probability threshold based on business cost. Start with 0.5, then report metrics at a few thresholds.
- Avoid accuracy as the main metric, even though classes are balanced.

---

## Final recommendations

### 1. Is this dataset suitable for the initial prototype?
**Yes, for a prototype of a customer-return risk model.** It has clean structure, no missing values, balanced classes, consistent train/test columns, and a clear submission format. It is good for building the data pipeline, training loop, API, and UI.

**Limits you must state honestly:**
- The signal is weak, so expect modest AUC (roughly 0.55–0.65).
- Some values are invalid and look synthetic.
- The label is a customer return, not a logistics RTO.
- The data does not prove Indian COD behavior.
- Do not present prototype scores as real business performance.

### 2. Features to exclude and why

| Feature | Decision | Reason |
|---|---|---|
| `order_id` | **Exclude** | Identifier only; causes overfitting; used only for submission mapping |
| `delivery_delay_days` | **Exclude from prototype** | Not known before dispatch; weak signal (−0.03); impossible negative values. Revisit as an optional post-dispatch experiment |
| `returned` | Target only | Never use as a feature |

### 3. Recommended final feature list (13 features)

**Numeric (8):**
- `customer_age`
- `past_purchase_count`
- `past_return_rate`
- `product_price`
- `discount_percent`
- `product_rating`
- `session_length_minutes`
- `num_product_views`

**Categorical (5):**
- `device_type`
- `product_category`
- `shipping_method`
- `payment_method`
- `used_coupon` (0/1)

**Target:** `returned`
**ID (not a feature):** `order_id`
**Optional later feature:** `delivery_delay_days` (separate post-dispatch model only)

### 4. Exact next steps for model training (after approval)

1. Create `backend/train.py` and load `backend/data/train.csv` and `backend/data/test.csv`.
2. Build a `ColumnTransformer`:
   - Numeric: domain clipping (and optional invalid flags) + `StandardScaler`.
   - Categorical: `OneHotEncoder(handle_unknown="ignore")`.
   - Keep `used_coupon` numeric.
3. Drop `order_id`, `returned` from features. Keep `y = train["returned"]`.
4. Set up `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
5. Train and evaluate in the same folds:
   - Logistic Regression (scaled pipeline).
   - Random Forest (`n_estimators=300`, `random_state=42`).
   - HistGradientBoostingClassifier or GradientBoostingClassifier.
6. For each model, log ROC-AUC, precision, recall, F1, and the confusion matrix at threshold 0.5.
7. Pick the best model by ROC-AUC and F1/recall balance. Save it with `joblib` to `backend/models/`.
8. Refit the chosen pipeline on all of `train.csv`, then predict `test.csv`.
9. Map predictions to `ID = test["order_id"]` and write `submission.csv` with columns `ID,returned` (0/1).
10. Add a short `MODEL_REPORT.md` with the comparison table, chosen threshold, and limitations.
11. Only then start the FastAPI service and Next.js UI.

**No model training has been done. Waiting for approval before model development.**
