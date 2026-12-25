# RETRA — Phase 2 Leakage Audit

**Scope:** leaked or future information in the prepared COD RTO modelling dataset.
**Prediction time (locked):** at order placement, before dispatch.
**Input:** `backend/audit/outputs/rto_cod_only.csv` (8,578 COD rows from `files/RTOdata.csv`).
**Prepared outputs:** `backend/ml/outputs/rto_modelling_dataset.csv`, `rto_features.csv`, `rto_target.csv`, `preparation_summary.json`.
**Reference:** Phase 1 report `backend/audit/RTO_PHASE1_AUDIT.md`.
No model was trained. No model performance was computed.

---

## 1. What counts as leakage here

Leakage is any input to a model that would not be honestly available when RETRA scores a new order at placement, or any information that accidentally reveals the answer (`isRTO`). Because the data spans only 26 days with a strong time trend, date information and identifiers are also dangerous: they can let a model learn "which week" and therefore the RTO rate instead of stable risk patterns.

---

## 2. Direct target leakage

| Check | Result |
|---|---|
| `is_rto` inside the feature matrix | **No.** `rto_features.csv` has only the 9 approved feature columns. `is_rto` is only in `rto_modelling_dataset.csv` and `rto_target.csv`. |
| Features computed from the target | **None.** The only derived columns are `zero_order_value` (from `order_value`), `delivery_charge_missing` (from `delivery_charge`) and the metadata `late_period_unverified` (from `placed_at`). None uses `isRTO`. |
| Target encoding / historical RTO rate | **Not created.** No district/customer/source RTO-rate features exist in the prepared files. |
| Leakage guard in code | `prepare_rto_data.py` asserts that feature names do not overlap metadata names, that `is_rto` is not a feature, and that row count is unchanged. |

---

## 3. Features recorded after order placement

| Candidate | Decision | Why |
|---|---|---|
| `OrderConfirmDayOverPhone` | **Excluded completely** | The confirmation call happens after placement. Phase 1 also showed the timestamp is unreliable: 77.8% of confirmation times are before placement, one cluster is shifted by about −6 h 01 m from 13 June, and some are up to 427 h after placement. |
| Confirmation delay / confirmation day-of-week | **Not created** | Both are derived from the post-placement confirmation timestamp and inherit the same problems. |
| Delivery outcome, courier, delivery date | **Not present** | The CSV has no courier column (all missing) and no delivery/attempt timestamp. |
| Everything else in the feature set | Known at placement | `order_value`, `order_type`, `order_source`, `district`, `delivery_charge`, cart and promotional flags are all order attributes fixed when the order is created. `zero_order_value` and `delivery_charge_missing` describe those same placement-time values. |

Checked in `preparation_summary.json`: `confirmation_timestamp_column_present: false`. No "confirm" column exists in the prepared outputs.

---

## 4. Identifier and time proxies

| Column | Risk | Action |
|---|---|---|
| `OrderId` | Phase 1: sorted descending and Spearman correlation ≈ 1.0 with placed time; an integer ID also leaks order sequence/date. | Excluded from features; kept only as `order_id` row identity in the dataset file. |
| `UserId` | Raw ID allows customer memorisation; 60% of COD rows come from repeat users. | Excluded from features; kept only as `user_id` metadata for time-aware checks. |
| `OrderPlacedDay` | The RTO rate falls from 28.6% (1–10 June) to 3.3% (21–26 June). Any calendar feature (date, day index, week) could learn the trend. | Used only as `placed_at` / `placed_date` for chronological splitting. Not in the feature matrix. Weekday/hour were considered and **excluded** for now because the 26-day window confounds them with the trend. |
| `late_period_unverified` | Derived from date; would act as a period/time feature. | Review flag only; not in the feature matrix. |

The prepared feature matrix was checked for columns containing `id`, `date`, `time` or `rto`: **none found**.

---

## 5. Duplicate and near-duplicate records across splits

Prepared data checks (from `preparation_summary.json`):

| Check | Result | Interpretation |
|---|---:|---|
| Duplicate `order_id` | 0 | Every row is a different order. |
| Rows sharing exactly the same 9 feature values (within whole data) | 2,614 | Low-cardinality features (common amounts, charges, districts) produce identical feature rows naturally. They are different orders, not copied rows. |
| Feature rows in proposed test that also match a training feature row | 648 of 2,312 (28.0%) | Expected overlap from common feature combinations. This is not duplicate-order leakage. Removing these rows would distort the time sample and would itself be a form of selective filtering; they stay. |
| Exact duplicate order in two split periods | 0 | Impossible: `order_id` is unique, and each row has one `placed_at`. |

So there is **no duplicate-order leakage across time splits**. The feature repetition means train and test share many feature patterns; that is expected with 9 low-cardinality features and is not leakage, but it means test rows are not "unseen feature values".

---

## 6. Customer overlap across splits (potential customer-history leakage)

No customer-level feature is used, so shared users across time splits do **not** leak into the model today. However, they matter for any future customer-history feature and for interpretation.

| Split pair | Users on left | Users on right | Shared users | Right-side rows from shared users |
|---|---:|---:|---:|---:|
| Train (1–10 Jun) vs Validation (11–15 Jun) | 1,795 | 1,797 | 200 | 318 |
| Train (1–10 Jun) vs Test (16–20 Jun) | 1,795 | 1,555 | 125 | 213 |
| Validation (11–15 Jun) vs Test (16–20 Jun) | 1,797 | 1,555 | 181 | 325 |
| Early (1–20 Jun) vs Late unverified (21–26 Jun) | 4,678 | 605 | 149 | 211 |

Rules for customer history (none implemented in Phase 2):
- Raw `user_id` is not a feature.
- If historical customer behaviour is added later (for example previous order count or previous RTO rate), each row's value must use only that user's orders with `placed_at` **strictly earlier** than the current row's `placed_at`. It must be recomputed for every split and never grouped over the full dataset.
- A user's first order has no history and needs an explicit "no history" value.
- Because 165 repeat users have only RTO orders, user-level target-rate features are especially risky and are **not recommended** without a dedicated audit.
- If user features are added in Phase 3, this audit must be rerun; shared-user rows (for example 213 test rows from train users) would then need review or grouped evaluation.

---

## 7. Preprocessing leakage

The preparation script uses **only deterministic rules**; it learns nothing from the data:

- Column renaming, text trimming, lowercasing, district capitalisation, `Unknown`/`unknown` replacement, Yes/No → 0/1, `zero_order_value` indicator, `delivery_charge_missing` indicator — all fixed rules applied row by row.
- No scaling, no encoding, no imputation, no binning, no outlier clipping, no feature selection, no resampling (no SMOTE), no synthetic rows, no relabelling.
- No category grouping was applied. Rare-level thresholds must be fitted on training rows only.

What must still be handled inside each training fold in Phase 3:
1. **Imputation:** the one missing `delivery_charge` stays empty. Fill it with a statistic learned from training rows only (for example the training median), keeping `delivery_charge_missing = 1`. Using a median from all rows would be mild preprocessing leakage.
2. **Encoding:** one-hot / categorical encoders must be fitted on training rows only. Unseen categories at validation/test time map to a known `Other`/`Unknown` bucket.
3. **Grouping rare levels:** choose the minimum count and build the mapping using training rows only.
4. **Any scaling or transformation** of numeric features: fit on training rows only.
5. **Threshold selection:** choose on validation rows only, never on test.

---

## 8. Outcome maturity and future-information risk in the label itself

This is the most serious issue, and it is not ordinary feature leakage:

- Phase 1 found the observed RTO rate falls sharply over time: 28.6% (1–10 June), 15.4% (11–15 June), 12.1% (16–20 June), 3.3% (21–26 June).
- A `No` label means "not recorded as RTO in this file at export time". It does **not** prove the parcel was delivered. Late orders may not have had time to fail delivery before the file was exported; this is **right-censoring**.
- Evidence inspected: the CSV has no export/collection date and no delivery/attempt date; the notebook has no dates or observation-window definition and also loads a second file (`RTO_data_new.csv`) that is not in this workspace; the public GitHub README (repo created 2019-08-06) gives no collection dates or follow-up window. The notebook metadata has no dates.
- Therefore every `No` label's maturity **cannot be established** from available evidence. A real time trend (campaign, season, operations change) is also possible and cannot be separated from censoring with one month of data.

Consequences:
- Even the proposed test period (16–20 June) may contain immature negatives. Its results would be a provisional internal estimate, not a trustworthy future-performance estimate.
- The 21–26 June period is **flagged as unverified** (`late_period_unverified = 1`, 809 rows, 27 RTO). Its negatives should not be trusted until the data owner confirms the export date and the minimum follow-up time for delivery outcomes.
- No maturity window was invented and no late rows were deleted; they are kept in the prepared data with the flag.

Recommended conservative use of records for modelling: **1–20 June (7,769 rows, 1,483 RTO, 19.09%)** as the provisional development sample; keep 21–26 June aside for verification/a stress check only. This is a provisional recommendation pending the data owner's answer, not a proven maturity cutoff.

---

## 9. Leakage audit conclusion

| Risk | Status |
|---|---|
| Target directly in features | Clean — target kept separate |
| Post-placement feature (confirmation timestamp) | Clean — excluded completely |
| Identifier features (`OrderId`, `UserId`) | Clean — metadata only, not in feature matrix |
| Date/time proxy features | Clean — placed date used only for splitting, not as feature |
| Duplicate orders across splits | Clean — 0 duplicate `order_id` |
| Preprocessing fitted on full data | Clean in Phase 2 — only deterministic rules; fitting rules documented for Phase 3 |
| Customer-history features | None implemented; time-aware rules documented for later |
| Target-derived transformations | None |
| Label maturity / right-censoring | **Unresolved** — cannot be proven from the data available; blocks a trustworthy final test set |

No model should be accepted as validated until the maturity question is resolved or the evaluation is explicitly framed as provisional on the early-period sample.
