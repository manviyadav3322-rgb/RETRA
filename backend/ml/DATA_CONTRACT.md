# RETRA — Prediction Data Contract (COD RTO Risk at Order Placement)

**Status:** design proposal only. No endpoint or schema has been implemented.
**Version:** draft contract `rto-contract-v1` (proposed), 2026-12-25.
**Prediction point:** when a COD order is **placed**, before dispatch and before any phone confirmation.
**Market assumption:** merchant-configured market and currency. RETRA targets Indian COD commerce in the future, but the current dataset is from a Bangladesh-market source and cannot be described as Indian.

> **Important:** RETRA has **no deployable RTO model yet**. Phase 3 models are exploratory, trained on 26 days of data with unverified outcome maturity. This contract defines what a future validated model must accept and return. It does not make the Phase 3 models ready for use. The existing product-return `/predict` endpoint and frontend stay on their current contract.

---

## 1. Scope and principles

1. **COD only.** Only manual/physical Cash-on-Delivery orders are in scope. The future model does not score prepaid, wallet, card, EMI or unknown payment methods.
2. **Available at placement only.** Every model input must be known when the order is placed. Confirmation timestamps, dispatch/delivery/RTO outcomes, courier scan events after placement, and post-delivery returns are **never** allowed as inputs.
3. **No identifiers as features.** `order_id` and `customer_key` may travel in the request for logging or history lookup, but are never model features.
4. **Scores are not probabilities.** The output is an experimental risk score (a ranking value). It must never be labelled or described as a calibrated probability until calibration is proven on matured data.
5. **Explicit unknowns.** Missing or unknown categorical values are represented with explicit `"unknown"` values, not invented guesses. Validation and rare-category grouping happen inside the model pipeline using training-only rules.
6. **Strict at the boundary.** Wrong types, out-of-range values, missing required fields and unknown categorical values are rejected with HTTP 422 and field-level reasons. The API does not silently coerce them.

---

## 2. Currency, units and time

| Item | Rule |
|---|---|
| Currency | One merchant-configured currency per deployment (for example INR). Mixed currencies are rejected at configuration/ingest level; the API does not convert currency. Amounts are in major units with up to 2 decimals. |
| Amount rules | `order_value >= 0`; `cod_amount >= 0`; `cod_amount <= order_value` (COD amount is the part of the order collected on delivery; partial COD is allowed only if the merchant supports it). `delivery_charge >= 0` when present; `false`/`true` are not accepted as numbers. |
| Time | ISO 8601 with explicit UTC offset or `Z`, stored/returned in UTC. Timestamps must not be in the future beyond a small clock-skew allowance (for example 5 minutes) relative to the server. |
| `order_placed_at` | Optional metadata (recommended). Used for latency checks, idempotency and, if approved later, customer-history as-of cutoffs. Not a direct model feature in the current feature policy. |

---

## 3. Request contract (proposed `POST /predict/rto`)

The schema is **versioned**. A model version declares the exact feature list it requires. Fields are grouped into required (minimum scoring set) and optional (allowed context that the current model may ignore; response lists them in `ignored_fields`).

### 3.1 Required fields (minimum scoring set)

| Field | Type | Validation | Meaning / notes |
|---|---|---|---|
| `order_value` | number | `>= 0`, finite, at most 2 decimals | Total value of the order in merchant currency. Zero is allowed (free/promotional order). |
| `order_type` | enum | `standard`, `express`, `same_day`, `unknown` | Shipping service chosen at placement. Merchant maps its own raw labels (`normal`, `standard`, etc.) to this enum before calling. |
| `order_source` | enum | `android`, `ios`, `mobile_web`, `desktop`, `marketplace`, `social`, `other`, `unknown` | Channel/device where the order was placed. Unrecognised raw values map to `unknown` at the adapter, not in the model. |
| `district` | string | 1–64 chars, trimmed, canonical region name/code per merchant | Delivery district or canonical region code. Do not send full street address, phone or name. Use a stable merchant-provided canonical code where possible. |
| `is_cart_order` | boolean | strict `true`/`false` | Cart checkout vs single-item "buy now". |
| `order_from_promotional_event` | boolean | strict `true`/`false` | Order placed during a marked promotion/campaign. |
| `payment_method` | enum | `cod` only in this contract version | The endpoint rejects anything other than `cod` (422) so non-COD orders are never scored by the RTO model. |

### 3.2 Optional fields (allowed, may be missing or ignored by a model version)

| Field | Type | Validation | Meaning / notes |
|---|---|---|---|
| `delivery_charge` | number or null | `>= 0`, finite, ≤ 2 decimals | Delivery fee charged to the customer. May be missing. |
| `cod_amount` | number or null | `>= 0`, `<= order_value` | Amount to collect on delivery. Useful for future fraud/partial-COD risk; not in the current feature set. |
| `order_id` | string | 1–128 chars, no spaces/PII | Merchant order reference for logging/idempotency. **Never a model feature.** Prefer a merchant-generated pseudonymous reference. |
| `customer_key` | string | 1–128 chars; pseudonymous, scoped to merchant | Stable surrogate key (`HMAC(merchant_secret, raw_customer_id)`) for future customer-history lookup. **Never a feature.** Raw phone/email/name is forbidden. |
| `product_category` | enum/string or null | 1–64 chars, trimmed, canonical per merchant | Category fixed at placement. Not in the exploratory baseline feature set; allowed for future model versions that declare it. |
| `item_count` | integer or null | `>= 1`, `<= 1000` | Number of items. Same future-use rule. |
| `order_placed_at` | timestamp or null | ISO 8601, not future | Placement time metadata. |
| `merchant_currency` | string or null | ISO 4217, must equal configured currency | Optional echo; mismatch is 422. |
| `metadata` | object or null | At most 10 keys; keys/values short; no PII | Adapter correlation (for example `source_system`, `export_batch`). Never used as model features; not echoed in full if it contains unknown data. Prefer no free text. |
| `history` | object or null | See Section 6 and `CUSTOMER_HISTORY_DESIGN.md` | Future customer-history aggregate block. **Not part of v1 of the endpoint**; a future major contract version only, when history features are actually approved and available. |

### 3.3 Categorical value handling

- The API accepts only the enum values listed for the contract version, including explicit `"unknown"`. Any other string returns 422 with the field name and allowed values.
- Merchant adapters are responsible for mapping their raw category labels into RETRA's canonical values. The contract does not accept arbitrary customer-entered text.
- Case/whitespace is normalised by trimming and comparing lower-case where safe; for `district`, trimming only (preserve merchant canonical form; exact match to a trained district map).
- Values not seen in training are handled inside the model's preprocessing pipeline using its stored rare-category mapping (for example mapped to `Other`) — never re-learned at request time. The response returns an `unseen_category_fields` warning so the caller knows the score relied on a fallback.
- No target encoding, no live frequency encoding, no "most common category" filling from live traffic.

### 3.4 Missing-value policy

| Situation | Rule |
|---|---|
| Required field missing or null | **422 validation error.** |
| Optional field missing or null | Accepted. The model pipeline applies the same missing handling used in training (for example training-fit median imputation for `delivery_charge`, or an explicit `unknown` category). |
| Missingness indicator | If the trained feature policy includes an indicator (for example `delivery_charge_missing`), the server derives it deterministically from the request. The model version metadata declares such indicators. |
| Missing `delivery_charge` when model expects it | Imputed inside the pipeline with the stored training statistic. No full-data or live-traffic statistic is used. |
| No prior customer history (future versions) | Represented explicitly with `has_prior_history = false` and defined missing values — never fill a fake history rate. Current v1 uses no history. |
| Unknown categorical level | Caller sends `"unknown"`; or an out-of-enum value is a 422. The model's rare-category fallback applies only to valid canonical levels absent from training. |
| Validation error format | HTTP 422, `detail` list with `loc`, `msg`, `type` per field, consistent with the existing FastAPI style. No partially scored response is returned. |

### 3.5 Example request (illustrative only)

```json
{
  "order_value": 749.0,
  "delivery_charge": 55.0,
  "order_type": "standard",
  "order_source": "android",
  "district": "Dhaka",
  "is_cart_order": false,
  "order_from_promotional_event": true,
  "payment_method": "cod",
  "order_id": "ord_pseudo_8f2c1a",
  "order_placed_at": "2026-12-25T09:40:00+05:30"
}
```

Note: the district value above is an example only. A deployed model would use the merchant's canonical market values, and Indian deployments would use Indian states/districts/pincodes after validation.

---

## 4. Response contract

Proposed response (`200 OK`). Anything not produced by the model version is omitted or `null`, never invented.

| Field | Type | Meaning / rule |
|---|---|---|
| `prediction_id` | string (UUID) | Unique ID for this scoring call (audit/logging). |
| `order_id` | string or null | Echoed pseudonymous merchant reference, if supplied. |
| `contract_version` | string | For example `rto-contract-v1`. |
| `model_name` | string | For example `retra-cod-rto`. |
| `model_version` | string | Immutable version, for example `rto-cod-v0.1.0`. Ties the response to exact training data, features and preprocessing. |
| `model_status` | enum | `exploratory`, `candidate`, `approved`. Until maturity and validation are resolved, only `exploratory` is allowed and the response must carry the limitation notice. An approved-production claim is forbidden while status is exploratory. |
| `prediction_timestamp` | timestamp (UTC) | Server time when the score was produced. |
| `risk_score` | float in [0, 1] | Model score for relative risk ordering. **Not a probability.** Higher means a higher model-implied RTO risk within the same feature/version context. |
| `threshold_used` | float in (0, 1) | Cut-off applied to produce `flagged_for_review`. Chosen from validation data for the model version (not a hard-coded 0.5) and documented in model metadata. |
| `flagged_for_review` | boolean | `risk_score >= threshold_used`. This is a triage flag, not a cancellation or fraud decision. |
| `risk_band` | enum or null | Optional coarse band defined by the model version (for example `lower`, `elevated`, `higher`). If included, bands must come from validated score cut-offs and carry the same "not a probability" note. Omit if not defined. |
| `score_semantics` | string | Fixed wording, for example: "Experimental RTO risk score from an uncalibrated model. Not a probability. Do not use as the only basis for cancelling or blocking an order." |
| `explanation` | object or null | Structured explanation (see below). Null if the model version does not support explanations. |
| `warnings` | list of objects | Non-fatal notices, for example `unseen_category_fallback` (`fields`: [...]), `legacy_missing_imputed` (`fields`: ["delivery_charge"]), `history_unavailable` (future versions). |
| `limitations` | list of strings | Readable limitations for this version (maturity unknown, single-market training, not calibrated, etc.). |
| `ignored_fields` | list of strings | Optional fields sent by the caller that this model version does not use. |

### 4.1 Explanation fields

If the model version supports explanations, return a limited, model-versioned explanation:

```json
{
  "method": "logistic_coefficients",
  "explanation_version": "rto-explain-v1",
  "top_reasons": [
    {"feature": "district", "value": "Dhaka", "direction": "higher_risk", "strength": "medium", "detail": "District level associated with higher training-period RTO risk."},
    {"feature": "zero_order_value", "value": true, "direction": "higher_risk", "strength": "medium", "detail": "Zero-value promotional order indicator."}
  ]
}
```

Rules:
- Explanations are **associations** from the model, not causal reasons and not proof that the order will be returned.
- Forbidden: raw customer identifiers, full address, phone numbers, free-text merchant data.
- Direction shows the feature's contribution sign; strength must be clearly labelled as relative (for example "relative contribution", no fake percentages unless method produces validated scale).
- Explanation values must match the model version and transformation actually used. Do not show "unseen fallback" as a normal district reason without a warning.
- If feature attribution is not reliable (for example one-hot coefficient scaling issues, unstable rare levels), return fewer reasons or null rather than misleading precision.

---

## 5. Model version and prediction timestamp

| Item | Proposal |
|---|---|
| Contract version | `rto-contract-v1`; breaking changes (new required field, changed enum, changed meaning of target) bump to `v2`. Response always echoes its contract version. |
| Model version | Immutable identifier `rto-cod-vMAJOR.MINOR.PATCH` stored with artifact hash, training period, data snapshot hash, feature list, preprocessing hash, threshold, calibration status, evaluation report reference and approval status in `metadata.json`. |
| Active version | Configured per deployment (`RTO_MODEL_VERSION` / `RTO_MODEL_DIR`); no implicit latest-file loading. Serving model must match `/rto/model-info` and response `model_version`. |
| Prediction timestamp | Server UTC time at score time. Recorded with the prediction log. The caller's placement time is stored separately if supplied. The model must not depend on wall-clock time (except optional history cutoffs in future versions). |
| Threshold and scores | Threshold belongs to the model version and is configurable only within the version's documented policy. Score meaning can change between versions — never compare raw scores across versions as if they were the same. |
| Default availability | Serving an exploratory model to real orders should be behind an explicit flag and restricted to internal testing until a model reaches `approved`. Otherwise `/predict/rto` returns 503 ("No approved RTO model is configured"). Never label exploratory output as production risk. |

---

## 6. Customer-history block (future, not v1)

To avoid mixing designs, v1 of the contract has **no** history fields. Future history features need a new contract version, the aggregates defined in `CUSTOMER_HISTORY_DESIGN.md`, and strict as-of-cutoff computation. When added, the request will carry either precomputed history or `customer_key` for server-side lookup — the choice depends on architecture approval, and the response must state which history cutoff timestamp was used. Raw customer ids never appear in a model feature vector.

---

## 7. What the current exploratory baseline actually accepts

For transparency, the Phase 3 candidate feature set is only:

`order_value`, `zero_order_value`, `delivery_charge`, `delivery_charge_missing`, `order_type`, `order_source`, `district`, `is_cart_order`, `order_from_promotional_event`.

The Phase 3 pipelines are **not** wired to this contract and are **not** deployable. A future approved model would need to be retrained on a proper merchant dataset with this contract, after resolving maturity, using the `backend/ml` workflow. Until then, the contract is a target specification.

---

## 8. Decisions needed from the merchant

1. Market, currency and canonical district/region/pincode granularity.
2. Exact source enums available in the merchant system for order source, order type and shipping service; who maps them to RETRA enums.
3. Whether zero-value COD orders exist and how they arise.
4. Which optional fields the merchant can supply at placement (delivery charge, COD amount, product category, item count, pseudonymous customer key).
5. Whether `order_placed_at` (with time zone) is available and trusted.
6. Whether partial COD exists and how `cod_amount` is defined.
7. Acceptable latency, retry/idempotency needs, and authentication method between merchant systems and RETRA.
8. Whether explanations are required in the first release and which method is acceptable.
9. Retention and privacy rules for prediction logs (see `PRODUCTION_ARCHITECTURE.md`).
