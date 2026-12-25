# RETRA — Feature Policy (Prediction at Order Placement)

**Scope:** COD RTO model for RETRA. Prediction time is **order placement, before dispatch**.
**Source table:** `backend/audit/outputs/rto_cod_only.csv` (8,578 rows; `MPD` + `MPC` only).
**Prepared by:** `backend/ml/prepare_rto_data.py` → `backend/ml/outputs/`.

A feature is included only if (a) it is known when the customer places the order and (b) it does not encode the order ID, customer ID, date/time or anything derived from the target. Predictive strength was **not** used as a reason to include a feature.

---

## 1. Decision table — every column in the COD dataset

| Original column | Decision | Reason | Transformation in prepared data | Available at order placement? |
|---|---|---|---|---|
| `OrderId` | **Exclude** as feature; keep as metadata `order_id` | Identifier. Phase 1 found it is perfectly ordered with placed time (Spearman ≈ 1.0), so it is also a date/time proxy. | Renamed and kept only in `rto_modelling_dataset.csv` for row identity. Not in `rto_features.csv`. | Yes, but not allowed (identifier / time proxy) |
| `UserId` | **Exclude** as feature; keep as metadata `user_id` | Raw customer ID must not be a model feature. It could let a model memorise customers. | Renamed and kept for time-aware checks only. Not in `rto_features.csv`. | Yes, but not allowed (identifier) |
| `OrderValue` | **Include** (`order_value`) | Order amount is fixed when the order is placed. Phase 1 found 360 zero-value COD orders worth keeping. | Integer BDT value, unchanged. No clipping, no log transform (any transform must be fitted on training data only). | **Yes** |
| *(derived)* `zero_order_value` | **Include** (`zero_order_value`) | Locked decision: keep zero-value orders and add a separate indicator. Phase 1 showed these 360 rows behave differently (all cart + promotional, 27.5% RTO). | `1` if `OrderValue == 0`, else `0`. Uses only `OrderValue`, no target. | **Yes** |
| `PaymentType` | **Exclude** as feature; keep as metadata `payment_type` | After COD filtering it is only `MPD` (8,553) and `MPC` (25), so it is almost constant. As a feature it adds almost no information and can mislead. | Renamed, kept in the dataset only. Not in `rto_features.csv`. | Yes, but constant inside COD |
| `District` | **Include** (`district`) | Delivery district is known at placement. Phase 1: 69 values, Dhaka has 25.7% RTO on 3,306 rows. | Text trimmed; first letter capitalised (`khulna City` → `Khulna City`, `khulna (Outside City)` → `Khulna (Outside City)`). Missing → `"Unknown"` (none in COD). Rare districts are **not** grouped in the prepared file; any grouping must be fitted on training data only. | **Yes** |
| `OrderSource` | **Include** (`order_source`) | Order channel/device source is known at placement. | Text trimmed and lowercased. Missing, empty or `-1` → `"unknown"` (138 COD rows were `-1`). Rare recorded labels (`others` 28, `byphone` 17, `ajkerdeal` 4, `www.google.com` 1) are kept as recorded for now. Grouping rare levels under a cutoff must be fitted on training data only. | **Yes** |
| `OrderType` | **Include** (`order_type`) | Shipping service type chosen at placement. Phase 1: normal 7,630 (18.0% RTO), express 632 (12.8%), missing 316. | Trimmed, lowercased; missing → `"Unknown"` (316 rows, locked decision). | **Yes** |
| `DeliveryCharge` | **Include** (`delivery_charge`) | Delivery charge is set when the order is placed. | Numeric; negative values rejected. **One missing row stays empty** and gets `delivery_charge_missing = 1`. Imputation must be fitted inside each training fold only (e.g. training-fold median). | **Yes** |
| *(derived)* `delivery_charge_missing` | **Include** (`delivery_charge_missing`) | Makes the one missing charge explicit instead of hiding it behind an invented number. | `1` if `DeliveryCharge` is missing, else `0`. | **Yes** (missingness of a placement value) |
| `IsCartOrder` | **Include** (`is_cart_order`) | Cart vs single-item order is known at placement. | `Yes` → `1`, `No` → `0`. No missing values. | **Yes** |
| `OrderFromPromotionalEvent` | **Include** (`order_from_promotional_event`) | Whether the order came from a promotional event is known at placement. | `Yes` → `1`, `No` → `0`. No missing values. | **Yes** |
| `OrderPlacedDay` | **Exclude as feature**; keep as metadata `placed_at`, `placed_date` | Needed to order rows and define the chronological split. The absolute date must not be a feature: Phase 1 found the RTO rate falls from 28.6% (1–10 June) to 3.3% (21–26 June), so any date/time feature would let a model learn the calendar trend instead of stable risk factors. | Parsed as datetime (`%m/%d/%Y %H:%M`) into `placed_at` and `placed_date`. Neither is in `rto_features.csv`. Weekday/hour are also excluded for now because they are confounded with the short date range. | Yes, but not used as feature |
| `OrderConfirmDayOverPhone` | **Exclude completely** | It is recorded after the order is placed (phone call), so it is not available at prediction time. Phase 1 also found unreliable chronology: 77.8% of confirmation times are before placement and one cluster is shifted by about −6 h 01 m. | Dropped. No confirmation-derived column exists in the prepared outputs. | **No** (post-placement) |
| `courierService` | **Exclude completely** | 100% missing in the COD subset (8,578/8,578). Locked rule: do not invent courier information. | Dropped. | **No** (value absent) |
| `isRTO` | **Target** (`is_rto`), never a feature | Target variable. | `Yes` → `1`, `No` → `0`. Kept only in `rto_modelling_dataset.csv` and `rto_target.csv`, never in `rto_features.csv`. | **No** (outcome) |
| `late_period_unverified` *(derived review flag)* | **Exclude as feature**; metadata only | Provisional review flag for orders placed on/after 2019-06-21, where the `No` labels may be immature (see `EVALUATION_PLAN.md`). It is derived from date, so it would act as a time feature. | `1` if placed on/after 2019-06-21 (809 rows), else `0`. Not in `rto_features.csv`. | **No** (review metadata) |

---

## 2. Final feature set (9 columns in `rto_features.csv`)

| Feature | Type | Missing after preparation | Handling |
|---|---|---|---|
| `order_value` | numeric (integer BDT) | 0 | Use as is |
| `zero_order_value` | binary 0/1 | 0 | Indicator only |
| `delivery_charge` | numeric (BDT) | **1** | Must be imputed using training-fold statistics only |
| `delivery_charge_missing` | binary 0/1 | 0 | Indicator |
| `order_type` | categorical: `normal`, `express`, `Unknown` | 0 | Encode inside training pipeline |
| `order_source` | categorical: `android`, `mobile-site`, `desktop`, `unknown`, plus 4 rare labels | 0 | Rare-level grouping fitted on training data only |
| `district` | categorical (69 levels) | 0 | Rare-level grouping fitted on training data only |
| `is_cart_order` | binary 0/1 | 0 | Use as is |
| `order_from_promotional_event` | binary 0/1 | 0 | Use as is |

There are **no** identifier, timestamp, target, confirmation, courier or `PaymentType` columns in the feature matrix.

---

## 3. Rules that must remain true during modelling (Phase 3)

1. Fit every learned step on the training rows only: imputation, category grouping, encoding, scaling, any binning. Apply the fitted step to validation and test rows.
2. Group rare categories (for example, levels with fewer than a chosen minimum count) using **training counts only**. Unseen levels in validation/test map to a single `Other`/`Unknown` bucket.
3. Do not add target encoding, RTO-rate-by-district, RTO-rate-by-customer or any feature computed from `is_rto`. The audit did not create any.
4. Do not add raw `user_id` or `order_id` as features. If historical customer features are ever proposed, they must use only orders placed **strictly before** the scored order; none are implemented now.
5. Do not add `placed_at`, `placed_date`, `late_period_unverified` or any date/time feature without a new leakage review. The single-month time trend is a major confounder.
6. Keep `delivery_charge_missing` in the feature set when imputing `delivery_charge`, so the model can tell a real value from a filled one.
7. Zero-value orders (360 rows) stay in the data. The `zero_order_value` flag lets the model separate them; do not drop or cap them silently.

---

## 4. Open questions passed to the next phase

- **DeliveryCharge missing (1 row):** should it be imputed with the training median plus indicator (current rule), or should the row be excluded? Current default: keep and impute in-fold.
- **Rare category cutoff:** a minimum count (for example 30 or 50 rows in training) keeps categories stable. It was not applied in this phase because it must be learned from training data only; the cutoff value is still to be chosen in Phase 3.
- **`order_value` transform:** raw amount is kept. Log or other monotonic transforms must be fitted/decided using training data only.
- **`order_source` rare labels:** currently kept as `others`, `byphone`, `ajkerdeal`, `www.google.com`. With a training-only grouping rule they will likely fall into `Other`. `-1` and missing are already `unknown`.

Most of these are technical choices for Phase 3, not blockers. The real blocker is **outcome maturity** (see `LEAKAGE_AUDIT.md` and `EVALUATION_PLAN.md`).
