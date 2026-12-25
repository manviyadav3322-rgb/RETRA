# RETRA — Evaluation Plan and Chronological Split Design (Phase 2)

**Scope:** planning only. No model was trained, tuned or evaluated. No accuracy, AUC or other performance number was computed.
**Data:** prepared COD RTO table, `backend/ml/outputs/rto_modelling_dataset.csv` (8,578 rows, 1,510 RTO = 17.60%).
**Prediction time:** order placement, before dispatch.
**Reference:** `backend/ml/feature_policy.md`, `backend/ml/LEAKAGE_AUDIT.md`.

---

## 1. Why a random split is not allowed

All COD orders fall between **1 June 2019 12:47** and **26 June 2019 09:20** — 26 days in one month. The observed RTO rate changes strongly over those days:

| Period | COD rows | RTO Yes | RTO rate |
|---|---:|---:|---:|
| 1–10 June | 2,741 | 785 | 28.64% |
| 11–15 June | 2,716 | 418 | 15.39% |
| 16–20 June | 2,312 | 280 | 12.11% |
| 21–26 June | 809 | 27 | 3.34% |
| All COD | 8,578 | 1,510 | 17.60% |

A random split would put orders from all dates on both sides. The model could then learn "late June = low risk" and score well on the mixed test set, while failing on future orders from a different period. It would also hide the distribution shift. A chronological split is required.

---

## 2. Outcome maturity investigation (critical issue)

### What was checked

| Source | Evidence found |
|---|---|
| `RTOdata.csv` | Placed range 1–26 June 2019. **No export date, collection date, delivery date, attempt date or status-date column.** The only second timestamp is `OrderConfirmDayOverPhone` (phone confirmation, itself unreliable). Confirmation times exist for every row including 26 June, but a confirmation call is not proof of delivery or RTO completion. |
| Notebook | No collection date, no snapshot date, no observation-window definition. It loads `RTOdata.csv` and a second file `RTO_data_new.csv` (not present here), concatenates them, and drops the timestamps. No mention of how long after placement labels were taken. |
| Public GitHub repo (`Rezwanul-Haque/RTO_Classification`) | README only restates the problem. Repo created 2019-08-06. No dataset collection window or outcome follow-up period is documented. |
| `audit_summary.json` / Phase 1 report | Confirmed the fall in RTO rate and unreliable confirmation chronology. |

### Findings

- **It cannot be established that every `isRTO = No` order had enough time to complete its delivery lifecycle before the data was labelled.**
- A `No` can mean "delivered successfully" **or** "outcome not yet known when the file was exported and recorded as No". The file gives no way to tell these apart.
- Signals consistent with right-censoring (not proof):
  - Very sharp fall: 42.1% on 2 June → 12.5% on 20 June → 3.5% on 21 June → 0.8% on 22 June.
  - Order volume also collapses after 20 June: 304 orders (20 June) → 289 → 256 → 160 → 76 → 27 → 1 (26 June), which is consistent with a snapshot taken while the last days were still arriving.
  - Late orders have confirmation calls recorded, but no outcome-completion timestamp.
- Alternative explanation: a real change in customer/order mix or a campaign ending around 20 June. With one month and no pre-period baseline, censoring and real trend **cannot be separated**.
- No maturity window (such as "7 days" or "14 days") is invented. No rows are dropped. Instead, 21–26 June rows carry `late_period_unverified = 1` as a review flag.

### Conservative recommendation

- Treat orders placed **1–20 June (7,769 rows, 1,483 RTO, 19.09%)** as the provisional modelling sample.
- Keep **21–26 June (809 rows, 27 RTO, 3.34%)** as **unverified**. Do not use it for final evaluation or model selection until the data owner confirms:
  1. the date the dataset was exported/extracted, and
  2. the minimum follow-up time allowed after placement for a delivery/RTO outcome to be recorded.
- Even the 16–20 June period may contain a few immature negatives, so any result from it must be labelled **provisional**.
- If the data owner cannot confirm the observation window, RETRA can still be developed on 1–20 June, but **no result can be claimed as a trustworthy estimate of future production performance**, and the 21–26 June rows cannot be used as evidence of low risk.

---

## 3. Proposed chronological split (provisional)

Use only the early sample (1–20 June, 7,769 rows). Order by `placed_at`, never randomly.

| Set | Dates (placement date, inclusive) | Rows | RTO Yes | RTO No | RTO rate | Purpose |
|---|---|---:|---:|---:|---:|---|
| **Train** | 2019-06-01 to 2019-06-10 | 2,741 | 785 | 1,956 | 28.64% | Fit all preprocessing and models |
| **Validation** | 2019-06-11 to 2019-06-15 | 2,716 | 418 | 2,298 | 15.39% | Compare models, choose threshold, early stopping |
| **Test** | 2019-06-16 to 2019-06-20 | 2,312 | 280 | 2,032 | 12.11% | Touch once at the end for a provisional estimate |
| **Review only** | 2019-06-21 to 2019-06-26 | 809 | 27 | 782 | 3.34% | Not for evaluation; verification / sensitivity only |

Rules:
- Boundaries fall on whole calendar dates; no order is split mid-day.
- Fit imputation, encoding, rare-category grouping and scaling on **training rows only**; apply to validation and test.
- Choose models and thresholds on **validation only**. Do not look at test repeatedly. Use test once after decisions are frozen.
- If threshold tuning needs more data, use rolling-origin folds inside the training period (for example 1–4 June train → 5–7 June validate; 1–7 train → 8–10 validate) rather than touching test.
- Report results by period (train, validation, test) because the RTO rate itself changes; a single pooled number hides the drift.

### Is this split feasible?

It runs, but it is fragile and should be stated as provisional:

- **Short history:** only 20 usable placement days. Train, validation and test are 10, 5 and 5 days. Each set is one contiguous block, so one unusual day has large influence.
- **Small test set:** 2,312 rows with 280 RTO positives. Recall/precision estimates will have wide uncertainty; report raw counts/confusion matrix and confidence intervals, not just percentages.
- **Large distribution shift:** train RTO 28.6% vs validation 15.4% vs test 12.1%. This is not a random sample of the same population. A useful model must still rank risk well under this shift; raw score calibration will not transfer and must not be claimed.
- **Single month:** no seasons, no month-end effects, no festival periods, no stable weekday baseline.
- **Maturity uncertainty:** even the test block (16–20 June) could include immature `No` labels; its RTO rate may be understated.

**Can a trustworthy test set be established from this file alone? No.** The chronological test block is a reasonable *provisional internal* check with clear caveats, but it cannot be called a reliable production test set. A trustworthy evaluation needs either (a) confirmation of export date and outcome follow-up window from the data owner, and ideally (b) newer, fully matured orders from a later period.

---

## 4. Evaluation plan (for Phase 3, not run now)

### 4.1 Metrics

Positive class = `is_rto = 1` (RTO). Base rate in COD is 17.6%; even in train it is 28.6%. Accuracy is misleading, so it will not be a primary metric.

| Metric | Role | Why it matters for RETRA |
|---|---|---|
| **PR-AUC** (area under precision–recall curve) | **Primary ranking metric** | Focuses on how well the model finds the minority RTO class; a random/no-skill baseline is about the positive rate (≈0.18 overall, ≈0.29 in train). |
| **ROC-AUC** | Secondary summary | Shows overall separation of RTO vs non-RTO across all thresholds; less sensitive to class imbalance, so it is not used alone. |
| **RTO recall** (sensitivity) | Report at chosen threshold | Share of true RTO orders that the system flags. Missing RTO orders is costly. |
| **Precision** (PPV) | Report at chosen threshold | Share of flagged orders that actually become RTO. Low precision means many good orders are disrupted. |
| **Confusion matrix** | Report with raw counts | Shows TP, FP, FN, TN at the selected threshold. |
| **Precision at selected recall** | Planning metric | Example question: "If we want to catch 70% of RTO orders, how many good orders must we flag?" |
| **Recall at selected precision** | Planning metric | Example question: "If we can only act on flagged orders with at least 50% precision, what share of RTO orders do we catch?" |

Reported together with counts and a simple no-skill baseline (flag nobody / flag everybody by base rate). No single threshold such as 0.5 is assumed to be good. A model score is a ranking value, not a verified probability; do not describe it as calibrated.

### 4.2 False positives and false negatives in RETRA's business context

- **False positive (FP):** the model flags a COD order as high RTO risk, but the customer would have accepted the parcel. Typical consequences: extra confirmation call, delayed dispatch, asking for a prepayment, or cancelling the order. This creates operational work, may annoy a good customer and loses a sale. Many FPs make the system unusable even if recall is high.
- **False negative (FN):** the model says low risk, but the order becomes RTO. Consequences: forward shipping, failed delivery attempts, return shipping to the seller, handling costs and tied-up stock. Missed RTOs cost real courier money.
- **Trade-off:** lowering the threshold catches more RTO orders (higher recall) but flags more good orders (lower precision). Because only ~18% of COD orders are RTO, flagging every order gives 100% recall but only ~18% precision. The threshold must be chosen from validation results using the business cost of a missed RTO vs a wrongly flagged order and the team's daily review capacity — not fixed at 0.5.
- **Threshold and score presentation:** any threshold selected on validation is provisional; report the metrics at it, and report full curve points (precision at recall / recall at precision) so the decision does not depend on one arbitrary cut-off.

### 4.3 Reporting discipline

- Primary headline numbers: validation and test metrics from the early-period chronological split, labelled **provisional**.
- Always include: test period date range, number of rows, number of RTO positives, base RTO rate, chosen threshold and how it was chosen, and confusion matrix counts.
- Report results on the late unverified period (21–26 June) only as a separate stress check, clearly marked unverified; it must not be used to select models or thresholds.
- Compare against a trivial baseline and at most a small set of simple, pre-declared models; the dataset is small (2,741 train rows), so heavy tuning would overfit. No resampling/SMOTE is planned; if class weighting is tried, it is fitted on training data only.
- Subgroup checks (for example Dhaka vs outside Dhaka) can be reported descriptively, but many district groups have very few rows; do not overinterpret small groups.

---

## 5. Blockers before Phase 3

1. **Observation window / export date unknown** → label maturity unresolved. Needed from the data owner to confirm which dates are safe to evaluate.
2. **Tiny time-span and sample** → split above is provisional and has wide uncertainty; results cannot be claimed as production performance.
3. **Real drift vs censoring cannot be separated** with this file alone.
4. **One missing `DeliveryCharge`** is a minor technical issue, handled by in-fold imputation with an indicator (no blocker).
5. **Rare-category cutoff and threshold** must be chosen in Phase 3 using training/validation data only (technical choices, not blockers).
