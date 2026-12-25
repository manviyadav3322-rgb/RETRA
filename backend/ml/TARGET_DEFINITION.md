# RETRA — Target Definition for COD RTO

**Status:** design proposal only. No relabelling of existing data and no model training happened in this phase.
**Applies to:** future RETRA COD RTO modelling datasets and evaluation. It is **not** applied to the current `RTOdata.csv`, whose `isRTO = No/Yes` field collapses unknown/immature outcomes.

---

## 1. The prediction target in one sentence

> `is_rto = 1` only when a dispatched COD order **completes the Return-to-Origin process**; `is_rto = 0` only when the order reaches a **confirmed successful delivery**; every other state (cancelled before dispatch, still in transit, RTO initiated but not completed, lost/disputed, incomplete records) is **unresolved or excluded**, never automatically 0.

This target answers a specific question: *"For a COD order that is dispatched, will it come back to the seller as RTO rather than being delivered?"* It does not mix in pre-dispatch cancellations, delivery failures still in progress, or post-delivery customer returns.

---

## 2. Why the old `isRTO = No` is not a trustworthy negative

Phase 1–4 found:
- The current CSV has only `Yes`/`No` for `isRTO`, with no delivery date, RTO date, cancellation date, or export date.
- Observed RTO fell from 28.64% (1–10 June) to 3.34% (21–26 June 2019). This may be right-censoring: recent orders labelled `No` before their delivery outcome was known.
- There is no way to tell "delivered" from "not yet delivered" in the existing data.
- The confirmation timestamp is not a delivery outcome.

Therefore, a `No` in the current file **cannot** be treated as a confirmed successful delivery. The new target definition avoids that error by requiring explicit terminal outcomes and timestamps.

---

## 3. Outcome states (lifecycle model)

Every order is classified into exactly one **terminal outcome** at a given data extraction time. Intermediate events may exist in the raw shipment timeline; they are not terminal labels.

### 3.1 Canonical order states (raw statuses mapped to these)

| Canonical state | Meaning | Terminal for RTO target? | Example raw statuses / events |
|---|---|---|---|
| `placed` | Order created, payment method COD | No | `PLACED`, `PENDING`, `READY_TO_SHIP` (not yet dispatched) |
| `pre_dispatch_cancelled` | Cancelled by customer/seller/merchant before handing to courier | **Excluded** (separate outcome) | `CANCELLED` before pickup, no dispatch event |
| `dispatched` | Handed to courier / picked up / in transit | No (unless later terminal) | `SHIPPED`, `IN_TRANSIT`, `OUT_FOR_DELIVERY` |
| `delivery_attempt_failed` | A delivery attempt failed; parcel still moving | No (intermediate) | `UNDELIVERED`, `ATTEMPT_FAILED`, `RTO_LOCKED` (not yet terminal) |
| `delivered` | Confirmed successful delivery (parcel handed over; COD collected where applicable) | **Yes → `is_rto = 0`** | `DELIVERED`, `POD_CONFIRMED` |
| `rto_initiated` | Courier/merchant started return to origin; parcel not yet back | No (wait until completed) | `RTO_INITIATED`, `RTO_MARKED`, `RETURN_TO_ORIGIN_INITIATED` |
| `rto_completed` | Parcel returned and received back at origin/warehouse/seller | **Yes → `is_rto = 1`** | `RTO_COMPLETE`, `RETURNED_TO_ORIGIN`, `RTO_DELIVERED_TO_SELLER` |
| `post_delivery_return` | Customer asked for a return/refund **after** successful delivery | Target stays `0` for RTO; tracked separately as a distinct event | `RETURN_REQUESTED`, `REFUND_COMPLETED`, reverse pickup after delivery |
| `lost_or_disputed` | Lost in transit, damaged, disputed, write-off, or conflicting records | **Excluded / unresolved** | `LOST`, `DAMAGED`, `DISPUTE`, conflicting terminal statuses |
| `unknown_incomplete` | No trustworthy status, missing event history, or only stale records | **Unresolved** | blanks, only placement event, extraction before any update |

### 3.2 Terminal label assignment rules

Evaluate **at the extraction timestamp** `extracted_at` using the full event history available then:

1. If terminal status is `rto_completed` with a valid completion timestamp `<= extracted_at` → **`is_rto = 1`**, `label_status = "resolved_positive"`.
   - If a later event says `delivered` too, the order has conflicting terminals → move to `lost_or_disputed` / unresolved until verified. Do not pick the first or the "better" outcome silently.
2. Else if terminal status is `delivered` with a valid delivery timestamp `<= extracted_at` → **`is_rto = 0`**, `label_status = "resolved_negative"`.
   - A later `post_delivery_return` does **not** change the RTO label; it is stored as `post_delivery_return = 1` with its own timestamp. (Post-delivery returns are a different prediction problem.)
3. Else if the order was cancelled **before any dispatch event** → **`is_rto = NULL`**, `label_status = "excluded_pre_dispatch_cancel"`, `exclusion_reason = "pre_dispatch_cancelled"`. It is not a negative; it may be used in a separate cancellation-risk analysis later.
4. Else if RTO is initiated but not completed, or the last event is a failed attempt/in-transit, or no terminal event exists → **`is_rto = NULL`**, `label_status = "unresolved"`. Do not set 0, even if the order is old.
5. Else if status is lost/damaged/disputed/conflicting → **`is_rto = NULL`**, `label_status = "excluded_other"` with reason. Keep counts and investigate.
6. Orders that never dispatched but remain open → unresolved/excluded, not 0.

**Never** use delivery-attempt failure as a positive by itself, because some failed attempts end in successful re-attempt delivery. **Never** use `rto_initiated` as a positive by itself, because some RTO-initiated shipments are recovered or data can be stale; require completion.

### 3.3 Binary target column

| Column | Type | Definition |
|---|---|---|
| `is_rto` | nullable integer (`0`, `1`, or empty) | `1` = resolved RTO completed; `0` = resolved successful delivery; empty for unresolved/excluded. |
| `label_status` | enum | `resolved_positive`, `resolved_negative`, `unresolved`, `excluded_pre_dispatch_cancel`, `excluded_other`. |
| `exclusion_or_unresolved_reason` | string or null | Reason code when `is_rto` is empty. |

Modelling code must filter explicitly (`label_status == "resolved_positive" / "resolved_negative"` and `is_rto.notna()`) and log counts. It must never fill `is_rto` with 0.

---

## 4. Required timestamps and audit fields (per order)

| Field | Definition | Required |
|---|---|---|
| `placed_at` | Order creation time with time zone | Yes |
| `dispatched_at` | First courier handover/pickup event | Yes (blank for pre-dispatch cancellations) |
| `delivered_at` | Confirmed delivery completion time | When delivered |
| `rto_initiated_at` | First RTO-initiated scan | When RTO initiated |
| `rto_completed_at` | Return received at origin/seller/warehouse | When RTO completed |
| `cancelled_at` | Cancellation time | When cancelled |
| `last_event_at` | Latest event timestamp known in the export | Yes |
| `extracted_at` | Timestamp when the data export/snapshot was taken | **Yes — per extraction** |
| `source_snapshot_id` | Identifier for export batch/snapshot | Yes |
| `post_delivery_return_at` | Return/refund timestamp after delivery | When applicable |
| `courier_status_text` | Raw status wording (for audit mapping) | Recommended |

All timestamps UTC or explicitly offset; validate ordering (for example `placed_at <= dispatched_at <= terminal event`; conflicts are flagged and audited, not silently corrected).

---

## 5. Observation window and label maturity

Because RTO can take days or weeks (delivery attempts, reverse pickup, warehouse receipt), the label of a recent order is not mature just because it was placed a while ago.

### 5.1 Rules (to measure from real merchant data, not guessed now)

1. **Extraction snapshot rule:** store `extracted_at` on every export. An order is resolved only if a terminal event exists with timestamp `<= extracted_at`. Otherwise it stays unresolved — **no automatic negative**.
2. **Maturity is demonstrated per cohort:** group orders by placement date and measure the share with a terminal outcome, and the distribution of `days_to_outcome = terminal_at - placed_at`. Use the observed distribution to define a minimum follow-up window (for example a window covering most outcomes, to be agreed with the merchant; **no numeric window is assumed in this design**).
3. **Censoring check:** compare at least two extraction snapshots taken several weeks apart (for example `extracted_at` day X and day X+30). An order that was `No`/unresolved at the first snapshot and becomes `rto_completed` later proves that early snapshots cannot be used as final negatives. Report `flip_rate` by placement cohort.
4. **Cohort maturity report:** for each placement week/month: total COD orders, dispatched, resolved positives, resolved negatives, unresolved (by age bucket), pre-dispatch cancellations, lost/disputed, and share resolved. The unresolved rate among old enough orders is a maturity red flag.
5. **Eligibility for modelling:** an order enters the binary modelling dataset only when `label_status` is `resolved_positive` or `resolved_negative` **and** it falls inside the approved mature placement window, where the window is confirmed from measured time-to-outcome (not invented). Recent immature cohorts must be excluded from training **and** from test; do not label them 0.
6. **Staged/late-label ingestion:** terminal outcomes that arrive later must be joinable to past orders (pseudonymous order reference) so labels can be updated. Prediction logs should not be used to backfill labels; outcomes come from the merchant/courier system.

### 5.2 Dataset columns for label maturity

| Column | Purpose |
|---|---|
| `is_rto` | 0/1 or null (target) |
| `label_status` | resolved / unresolved / excluded |
| `placed_at`, `dispatched_at`, terminal timestamps | Time-to-outcome and ordering checks |
| `extracted_at` | Snapshot time |
| `days_to_outcome` | `terminal_at - placed_at` in days (null if unresolved) |
| `follow_up_days` | `extracted_at - placed_at` in days |
| `is_mature_cohort` | Whether the placement cohort meets the approved observation rule (defined after measurement; do not invent before seeing data) |
| `outcome_source` | `courier_webhook`, `merchant_export`, `reconciliation`, etc. |
| `status_confidence` | high / medium / low depending on source agreement |

---

## 6. What is excluded from this target and tracked separately

These states must never be folded into `is_rto = 0` or `is_rto = 1`:

- **Pre-dispatch cancellation:** no dispatch happened, so RTO risk conditional on dispatch does not apply. Keep as a separate category and, if useful later, a separate cancellation model.
- **Unresolved / in-progress orders:** no terminal outcome yet at extraction.
- **Delivery attempt failed (intermediate):** not terminal; could still end delivered or RTO.
- **RTO initiated but not completed:** not yet returned to origin.
- **Lost/damaged/disputed:** different operational failure; exclude from binary target unless a merchant explicitly defines otherwise.
- **Post-delivery customer return/refund:** the RTO target is 0 (it was delivered), but the event is tracked separately as a different outcome. Do not mix product returns into RTO training.

**Two-question design (future option):** a merchant may want a combined "failed COD" model that includes pre-dispatch cancellations. That would be a **separate target and separate model**, not this one. Do not mix without explicit approval.

---

## 7. Relationship to prediction time (order placement)

- Prediction is made at **placement**, before dispatch and before any phone call. Training rows are COD orders that were placed and later dispatched, with a matured terminal outcome.
- Pre-dispatch cancelled orders are not negatives for the RTO model because the model scores orders before they are cancelled. Excluding them is consistent: the question is "if dispatched, will it RTO?".
- During deployment, the model will also score orders that later get cancelled before dispatch. That is acceptable for triage, but in evaluation we must report this population gap: the training population is conditioned on dispatch. Track `pre_dispatch_cancel_rate` separately as an operational metric; do not silently treat those as correct negatives.
- Features must be available at placement (see `feature_policy.md` and `DATA_CONTRACT.md`). Outcome and status fields are used for labels and evaluation only, never as inputs.

---

## 8. Evaluation consequences

- Chronological split only. Frozen test set chosen from **mature** placement periods, after the observation window is confirmed. Never random split.
- Holdout rows are selected by placement date and must all have reached maturity at the extraction time used for final evaluation.
- Do not report test performance while any holdout cohort still has unresolved terminal outcomes; report the unresolved rate and wait or narrow the cohort.
- Keep unresolved/excluded counts in every dataset summary and model report.
- Threshold selection uses validation data only; target semantics (0 = delivered, 1 = RTO completed) must be stated on every report and in `/rto/model-info`.

---

## 9. Decisions needed from the merchant / data owner

1. Raw status vocabulary and which exact statuses mean **dispatched**, **delivered**, **rto_completed**, **pre-dispatch cancelled**, **post-delivery return**, **lost/damaged/disputed**.
2. Whether "delivered" is confirmed by courier proof-of-delivery and/or COD remittance; how disputes are handled.
3. Whether RTO completion means received back at seller, warehouse, or courier origin hub (which one defines "completed").
4. Availability and reliability of timestamps for placement, dispatch, delivery, RTO initiation/completion, cancellation, and data extraction.
5. The export/extraction process: can snapshots include `extracted_at` and be repeated later for maturity tracking?
6. Whether pre-dispatch cancellations should also be modelled separately later.
7. Whether post-delivery returns exist in the same status field and how to separate them.
8. How late-arriving outcomes can be reconciled with historical orders (pseudonymous join key).
9. Minimum follow-up/maturity window after measuring the merchant's outcome time distribution (approval required; no default is assumed).
