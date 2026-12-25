# RETRA — Customer History Feature Design (Leakage-Safe)

**Status:** design proposal only. **Not implemented.** No history features exist in the Phase 3 baselines or prepared dataset.
**Purpose:** define how repeat-customer history could be used for COD RTO risk without leaking future information or raw customer identity, once a real merchant dataset with a stable pseudonymous customer key is available.

---

## 1. Why customer history needs its own design

Phase 1–2 found:
- 60.3% of COD rows in the current data come from repeat users (2+ orders); max 19 orders by one user.
- 306 multi-order users have mixed RTO outcomes; 165 have only RTO orders.
- A random split would put the same customer on both sides. Raw `UserId` is excluded as a feature and must stay excluded.

If history is added later, three leakage risks must be controlled:
1. **Separate users per split? No** — real systems must score returning customers; we cannot exclude repeat customers. Instead the history feature must be computed **point-in-time** so it contains only information available before the current order.
2. **Order-time leakage:** using an order placed after (or at the same time as) the current order.
3. **Outcome-time leakage:** using a prior order's outcome that was not yet known when the current order is scored. Even if the prior order was placed earlier, its RTO may complete *after* the current order's placement. For example, a customer's 1 June order becomes RTO on 20 June; using that outcome for their 5 June order leaks the future.

---

## 2. Definitions: as-of cutoff and event time

For each scored order `i`:

- **Prediction/placement time** `T_i = placed_at_i` (strictly: use `history_cutoff_i = min(placed_at_i, prediction_timestamp_i)`; at placement the two should be close).
- A prior order `j` of the same pseudonymous customer is in scope only if:
  - `placed_at_j < history_cutoff_i` (**strictly earlier**; not `<=`).
  - If `placed_at_j == history_cutoff_i`, exclude all orders with that exact timestamp for that customer (timestamp ties cannot be ordered safely).
- A prior order's **outcome** is countable only if:
  - `outcome_timestamp_j < history_cutoff_i` (strictly before; `outcome_timestamp_j` is `delivered_at` or `rto_completed_at`) and `label_status_j` is resolved for RTO analysis.
  - If the outcome happened before the current placement, it is known.
- Prior orders that were placed earlier but whose outcome was not yet resolved at `history_cutoff_i` are counted as **pending at cutoff** and **excluded from RTO-rate denominators**.
- Pre-dispatch cancellations of prior orders: known only if `cancelled_at_j < history_cutoff_i`; tracked separately, not in RTO denominator.
- Nothing after `history_cutoff_i` may contribute: no later orders, no later status updates, no current-order outcome, no full-dataset group aggregates.

**Ordering:** sort all prior events by their timestamps. For outcomes, use event completion timestamps (`delivered_at`, `rto_completed_at`). For order counts, use `placed_at`. Never use ingestion time as a proxy for event time.

---

## 3. Candidate historical aggregates (proposed; not built)

All computed from the merchant's prior COD orders for the same pseudonymous `customer_key`, as of `history_cutoff_i`. "Prior" means strictly before the cutoff.

| Feature | Definition | Missing / cold-start rule |
|---|---|---|
| `has_prior_order` | 1 if at least one prior COD order exists, else 0 | 0 for first-time customer |
| `prior_cod_order_count` | Count of prior COD orders placed before cutoff (all statuses) | 0 |
| `prior_dispatched_count` | Count of prior COD orders with `dispatched_at < cutoff` | 0 |
| `prior_completed_rto_count` | Count of prior COD orders whose `rto_completed_at < cutoff` | 0 |
| `prior_successful_delivery_count` | Count of prior COD orders whose `delivered_at < cutoff` | 0 |
| `prior_pre_dispatch_cancel_count` | Count of prior orders cancelled before dispatch with `cancelled_at < cutoff` | 0 |
| `prior_pending_count` | Prior orders with no resolved outcome at cutoff (placed or dispatched but unresolved) | 0 |
| `prior_resolved_dispatched_count` | `prior_completed_rto_count + prior_successful_delivery_count` | 0 |
| `prior_rto_rate` | `prior_completed_rto_count / prior_resolved_dispatched_count` | **Missing (null) when denominator = 0**; do not use 0 or global rate unless explicitly fitted in pipeline with indicator |
| `prior_success_rate` | `prior_successful_delivery_count / prior_resolved_dispatched_count` | Missing when denominator = 0 |
| `days_since_previous_order` | `history_cutoff - max(placed_at of prior orders)` in days | Missing when no prior order |
| `prior_orders_last_30d` | Prior orders with `history_cutoff - placed_at <= 30 days` and `placed_at < cutoff` | 0 |
| `prior_orders_last_90d` | Same for 90 days | 0 |
| `customer_tenure_days` | `history_cutoff - min(placed_at of prior orders)` | Missing when no prior order |
| `prior_cod_value_sum` / `prior_cod_value_mean` | Sum/mean `order_value` of prior COD orders placed before cutoff | Sum 0; mean missing with no prior order |

**Recommended first version (if history is approved):** the small, interpretable set:
`has_prior_order`, `prior_cod_order_count`, `prior_completed_rto_count`, `prior_successful_delivery_count`, `prior_pending_count`, `prior_rto_rate`, `days_since_previous_order`, `prior_orders_last_90d`.

Optional later: consecutive RTO count, value-weighted prior RTO rate, time since last RTO. Each new feature needs its own leakage test and business justification. Do not create a large zoo of history ratios.

---

## 4. Missingness and cold start

- First-time customer: count features = 0, `has_prior_order = 0`, `days_since_previous_order` and rate features = missing. The model pipeline must handle them the same way as training (for example median imputation plus missing indicators, or a dedicated `no_history` level). Do not silently fill rates with 0 or a global average outside the pipeline.
- Pending outcomes: excluded from rate denominators; `prior_pending_count` tells the model history is incomplete. This distinction matters: a customer with 3 prior orders all still pending is not the same as a customer with 3 prior orders all delivered.
- Unknown customer key in production: treat as no history / unavailable, return a warning if the model version expects history. Never look up by phone/name or fuzzy matching.
- Tie handling: orders exactly at the cutoff timestamp are excluded (no arbitrary ordering).
- Time zone: all comparisons UTC.

---

## 5. Computation protocol (offline + online consistency)

When implemented later, use two computation paths and check they agree:

### 5.1 Training/evaluation (offline, point-in-time)

For every order row:
1. Take `history_cutoff = placed_at_i`.
2. Filter that customer's orders where `placed_at < history_cutoff`.
3. For each prior order, determine resolved outcome **only if** its outcome timestamp exists and is `< history_cutoff`; otherwise mark pending at cutoff.
4. Compute aggregates using only those rows.
5. Never group over the full dataset. Never use `groupby` without the per-row cutoff filter. A vectorised implementation may use as-of merges or event-sorted running aggregations, but tests must prove no future event is included.

**Critical:** evaluate this per row, not per customer over all time. A simple per-customer lifetime aggregate (for example total RTO count across all orders) is **forbidden**.

### 5.2 Production (online)

At scoring time, fetch the customer's prior order/outcome history from a feature store or database using `customer_key` and compute the same aggregates where `event_timestamp < history_cutoff`. The online service must use the same feature code/mapping version as training (registered with the model version). If history is unavailable at scoring time, return the model's defined "history unavailable" path and a warning; do not silently impute from recent traffic.

### 5.3 Validation tests before any history feature is used

| Test | Requirement |
|---|---|
| Time-travel test | Recompute features for the same order with data truncated at cutoff; results must equal features computed from the full dataset. Any difference = leakage. |
| Future-order injection test | Modify one future order's outcome/status; features for earlier orders of the same customer must not change. |
| Tied-timestamp test | Orders at the exact same timestamp are excluded from each other's history. |
| Batch vs online parity | Same input and same cutoff give identical feature values in both paths within floating tolerance. |
| Cold-start test | First-time customer returns the documented missing/zero pattern. |
| Post-cutoff outcome test | Changing a prior order's outcome timestamp to after cutoff must remove it from resolved counts/rates and move it to pending. |
| Audit | Every model version records the history feature code version and cutoff semantics; retraining after history changes requires version bump. |

---

## 6. Leakage controls and forbidden operations

Forbidden without exception:
- Raw `customer_key` / `user_id` as a model feature.
- Customer-level aggregates computed over all orders, all dates, or the full target period.
- Using current-order target/outcome or any later order to build features.
- Using prior order outcomes whose completion timestamp is after the current placement/cutoff.
- Target encoding of customer (for example full-data RTO rate) or any full-dataset frequency/count encoding.
- Calling the model on a customer's later orders using features from the final dataset snapshot without time travel.
- Excluding repeat customers from evaluation to "avoid leakage" (the correct fix is point-in-time features; excluding them would mismatch deployment).

Evaluation rules:
- Chronological split remains mandatory. History features must be recomputed for validation/test using only prior times, not copied from a full-history table.
- Report metrics separately for customers with and without prior history, because history signal may dominate and cold-start performance may differ.
- Because users can appear across train and validation/test (inherent in deployment), a chronological split with point-in-time history is valid; do not randomly split and do not compute history from the whole training set.
- Shared merchant/pseudonymous key collisions must be tested; keys must be stable and merchant-scoped.

---

## 7. Privacy and data minimisation

- Use a merchant-scoped pseudonymous key (for example HMAC with a merchant secret and rotation policy). No names, phone numbers, emails or addresses in features, logs or model artifacts. No fuzzy identity matching.
- Store customer history in a restricted table/feature store with access controls, encryption at rest, and retention approved by the merchant. Do not dump raw order history into prediction logs.
- Merchant must confirm consent/legal basis for using prior order behaviour (including prior RTO outcomes) to score orders, and the retention/erasure policy.
- If the merchant cannot supply a stable pseudonymous key or outcome timestamps, **do not implement history features**; use the v1 feature set without history.

---

## 8. Decisions needed from the merchant

1. Can a stable pseudonymous customer key be provided across orders (and what identifier can be used without sending raw PII)?
2. Which prior outcomes are known and timestamped (delivered, RTO completed, cancelled), and are those timestamps event times (UTC)?
3. How far back is customer history complete? Are old orders migrated, or is history partial for older customers?
4. Are cross-device/guest checkout orders linkable to the same key? (False splits/linkages affect history.)
5. Retention/erasure rules and consent/legal basis for using history at scoring time.
6. Whether the online service can query history at placement within the latency budget, or if the merchant will supply precomputed history in the request.
7. Whether history features are wanted at all for the first release (recommended: **not** in v1; add only after a mature dataset and base model exist).
