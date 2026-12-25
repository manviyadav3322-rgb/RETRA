# RETRA — Final Proposed API Contract (RTO Subsystem)

**Status:** Phase 6 design specification. **Not implemented; no routes or schemas exist yet.**
**Contract version:** `rto-contract-v1` (proposed).
**Applies to:** future RETRA COD RTO endpoints only. The existing product-return API (`/health`, `/model-info`, `/predict`) remains unchanged and keeps its current contract.
**Companion documents:** `CANONICAL_FEATURE_SPEC.md` (fields/enums), `TARGET_DEFINITION.md` (target meaning), `PRODUCTION_ARCHITECTURE.md`, `ARCHITECTURE_CONSISTENCY_REVIEW.md`.

> **Serving status today:** there is **no approved RTO model**. Any first implementation must ship with serving disabled/unavailable (503) until an approved, mature-data model exists. Exploratory Phase 3 models must never be served as if approved.

---

## 1. Endpoints

| Method | Path | Purpose | Availability now |
|---|---|---|---|
| `POST` | `/predict/rto` | Score one COD order placed before dispatch | Not implemented; future returns 503 until an approved model is configured |
| `GET` | `/rto/model-info` | Describe the active RTO model and its contract/feature vocabulary | Not implemented |
| `GET` | `/rto/health` | Health of the RTO subsystem only | Not implemented |

Rules:
- No conflict with existing `POST /predict`: FastAPI treats `/predict` and `/predict/rto` as separate routes. Existing routes, handlers, `ModelService`, schemas and responses remain untouched.
- All RTO routes live in a separate router/service (`backend/rto/` proposed) with separate schemas, config and artefact directory (`backend/rto_models/`).
- Auth: intended for server-to-server calls with per-merchant authentication in a later phase. No auth is defined in this prototype contract; do not expose the route publicly without it. No CORS entry is added for `/predict/rto` by default.
- Content type: `application/json; charset=utf-8` for POST requests/responses. Other content type → 415.

---

## 2. `POST /predict/rto`

### 2.1 Request schema `RtoPredictionRequest`

Strict Pydantic-style model: `extra="forbid"`; booleans are strict; numbers must be finite; `NaN`/`Infinity` rejected; strings trimmed where noted; timestamps ISO 8601.

**Required fields**

| Field | Type | Allowed / rules |
|---|---|---|
| `order_value` | number | `>= 0`, finite, ≤ 2 decimal places |
| `order_type` | enum | `normal`, `express`, `unknown` |
| `order_source` | enum | `android`, `mobile-site`, `desktop`, `other`, `unknown` |
| `district` | string | Trimmed; 1–64 chars; canonical district name/code or literal `unknown`; no full street address/PII |
| `is_cart_order` | boolean | Strict `true`/`false` |
| `order_from_promotional_event` | boolean | Strict `true`/`false` |
| `payment_method` | enum | `cod` only; any other value → 422 |

**Optional fields**

| Field | Type | Allowed / rules | v1 model use |
|---|---|---|---|
| `delivery_charge` | number or null | `>= 0`, finite, ≤ 2 decimals | Feature; missing → training-median imputation + warning |
| `cod_amount` | number or null | `>= 0`, finite, ≤ 2 decimals, `<= order_value` | Ignored → `ignored_fields` |
| `order_id` | string or null | 1–128 chars; pseudonymous merchant reference | Metadata only; echoed; never a feature |
| `customer_key` | string or null | 1–128 chars; pseudonymous, merchant-scoped; no raw PII | Ignored in v1; never a feature; not logged raw |
| `product_category` | string or null | 1–64 chars trimmed | Ignored → `ignored_fields` |
| `item_count` | integer or null | 1–1000, whole number | Ignored → `ignored_fields` |
| `order_placed_at` | timestamp or null | ISO 8601 with offset/`Z`; not > 5 min in the future | Metadata only; never a feature |
| `merchant_currency` | string or null | ISO 4217; must equal configured currency, else 422 | Config guard |
| `metadata` | object or null | ≤ 10 keys; short scalar values; no PII | Logging correlation only; not scored |

**Rejected fields:** any unknown/extra field, including derived or outcome fields (`zero_order_value`, `delivery_charge_missing`, `is_rto`, `risk_score`, `threshold_used`, `label_status`, `history`, `extracted_at`, etc.) → **422** `VALIDATION_ERROR`. Clients cannot override the threshold or supply outcomes. There is no `threshold` query parameter in v1; threshold is fixed per model version/merchant configuration.

Validation examples that return 422:
- missing required field; null required field; wrong type (`"true"` string for boolean, number for boolean, boolean for number);
- `order_value < 0`, non-finite, > 2 decimals;
- `cod_amount > order_value`;
- `payment_method = "prepaid"`;
- enum value outside the allowed list (including `standard`, `same_day`, `mobile_web`, `ios`, typos);
- empty/whitespace `district`, > 64 chars;
- `order_placed_at` more than 5 minutes in the future or without offset;
- `merchant_currency` different from configured currency;
- extra/unknown key.

**Example request**

```json
{
  "order_value": 1299.0,
  "delivery_charge": 65.0,
  "order_type": "normal",
  "order_source": "mobile-site",
  "district": "Pune",
  "is_cart_order": true,
  "order_from_promotional_event": false,
  "payment_method": "cod",
  "order_id": "ord_7f3a9c",
  "order_placed_at": "2026-12-25T10:15:00+05:30",
  "product_category": "fashion",
  "item_count": 2,
  "merchant_currency": "INR"
}
```

### 2.2 Success response (`200 OK`) `RtoPredictionResponse`

| Field | Type | Required | Meaning / rule |
|---|---|---|---|
| `prediction_id` | string (UUID) | Yes | Unique ID for this call |
| `order_id` | string or null | Yes (null if not supplied) | Echo of pseudonymous merchant reference |
| `contract_version` | string | Yes | `rto-contract-v1` |
| `model_name` | string | Yes | For example `retra-cod-rto` |
| `model_version` | string | Yes | Immutable version, for example `rto-cod-v0.1.0` |
| `model_status` | enum | Yes | `exploratory`, `candidate`, `approved`; currently no approved model exists |
| `target` | string | Yes | `cod_rto` (completed RTO vs confirmed delivery; full definition in model-info) |
| `prediction_timestamp` | timestamp (UTC) | Yes | Server time of scoring |
| `risk_score` | number [0, 1] | Yes | Ranking score; **not a probability** and not calibrated unless metadata says otherwise |
| `threshold_used` | number (0, 1) | Yes | Version threshold used for `flagged_for_review` |
| `flagged_for_review` | boolean | Yes | `risk_score >= threshold_used`; triage flag only, not a cancellation decision |
| `risk_band` | enum or null | Yes (may be null) | Optional defined bands (`lower`, `elevated`, `higher`); null in v1 unless model defines it |
| `score_semantics` | string | Yes | Fixed note: experimental uncalibrated risk score, not a probability, not sole basis for cancelling |
| `explanation` | object or null | Yes (may be null) | See Section 2.3; null if version has no validated explanation method |
| `warnings` | array of objects | Yes (may be empty) | Non-fatal notices; see Section 2.4 |
| `ignored_fields` | array of strings | Yes (may be empty) | Optional request fields this model version did not use (for example `product_category`, `item_count`, `cod_amount`, `customer_key`) |
| `limitations` | array of strings | Yes | Version limitations (maturity unverified, market, not calibrated, etc.) |

No `probability` field. `risk_score` must not be renamed to probability in API docs/UI. A score is only comparable within the same model version and input distribution; raw scores across versions are not comparable.

**Example response (illustrative only; not real model output)**

```json
{
  "prediction_id": "0e8e5d4e-61e8-4a52-9d7a-0e5c2b7f8a11",
  "order_id": "ord_7f3a9c",
  "contract_version": "rto-contract-v1",
  "model_name": "retra-cod-rto",
  "model_version": "rto-cod-v0.1.0",
  "model_status": "exploratory",
  "target": "cod_rto",
  "prediction_timestamp": "2026-12-25T04:46:02Z",
  "risk_score": 0.0,
  "threshold_used": 0.0,
  "flagged_for_review": false,
  "risk_band": null,
  "score_semantics": "Experimental RTO risk score from an uncalibrated model. Not a probability. Do not use as the only basis for cancelling or blocking an order.",
  "explanation": null,
  "warnings": [{"code": "unseen_category_fallback", "fields": ["district"], "message": "District not seen in training; mapped to the model's fallback category."}],
  "ignored_fields": ["product_category", "item_count", "merchant_currency"],
  "limitations": ["Outcome maturity unverified.", "Not calibrated; score is for ranking only."]
}
```

> The numeric values above are placeholders to show shape only (`0.0` is not a prediction). Real responses must come from an approved model.

### 2.3 Explanation object

| Field | Type | Rule |
|---|---|---|
| `method` | string | For example `logistic_coefficients`, `tree_feature_importance`; must match fitted model method |
| `explanation_version` | string | For example `rto-explain-v1` |
| `top_reasons` | array (0–5) | Each: `feature` (canonical feature name), `value` (safe transformed/display value, no PII), `direction` (`higher_risk` / `lower_risk`), `strength` (`low` / `medium` / `high`, relative only), `detail` (short text) |

Rules: explanations are associations, not causal claims; no fake percentages; no raw identifiers/PII; must reflect the actual transformations used; do not present fallback-mapped values as real categories without the warning; if reliable attribution is unavailable for the model version, `explanation` is `null`.

### 2.4 Warning codes

| Code | When | Fields |
|---|---|---|
| `unseen_category_fallback` | Valid canonical category value not in model's known levels, mapped to stored fallback (for example district → `Other`) | `fields`: affected field names |
| `delivery_charge_imputed` | `delivery_charge` absent/null; pipeline used stored training median; `delivery_charge_missing` set to 1 | `fields`: `["delivery_charge"]` |
| `history_unavailable` | Future history-enabled model version only; not used in v1 | `fields` optional |

Warnings do not change the HTTP status; they must be shown/logged as data-quality signals and counted in monitoring.

---

## 3. `GET /rto/model-info`

`200 OK` when an RTO model is configured and loaded; `503` if the RTO subsystem is disabled or no model is loaded (error envelope in Section 5). Response must not expose training rows, customer data or artefact file paths beyond a safe artifact identifier. Required fields:

| Field | Content |
|---|---|
| `model_name`, `model_version`, `contract_version` | Same identifiers as prediction responses |
| `model_status` | `exploratory` / `candidate` / `approved` |
| `target` | Object: `name` (`cod_rto`), `positive_class` (`is_rto = 1: dispatched COD order with completed RTO`), `negative_class` (`is_rto = 0: dispatched COD order with confirmed delivery`), `description`, `excluded_or_unresolved` list (pre-dispatch cancellations, unresolved/in-progress, lost/disputed, post-delivery returns) and reference to `TARGET_DEFINITION.md` semantics |
| `training_period` | Placement date range, extraction timestamp/snapshot ID(s), market/currency; "not applicable / exploratory historical dataset" where unknown |
| `feature_list` | Exact ordered model feature names (Section 3 of `CANONICAL_FEATURE_SPEC.md`) |
| `input_schema` | Required/optional request fields, derived-feature rules, missing-value policy |
| `category_vocabulary` | Per categorical field: allowed external canonical values, known training levels, fallback behaviour/label, canonical district list or format note |
| `threshold_used` | Threshold in this model version and short selection note (selected on validation, not a default 0.5) |
| `score_semantics` | Fixed "not a probability / uncalibrated" statement |
| `calibration_status` | `not_calibrated` unless a future version has validated calibration |
| `explanation` | Method name/version or null |
| `evaluation_summary` | Reference to validated evaluation report and high-level metrics clearly labelled exploratory; no fabricated metrics; no holdout reuse claims. For exploratory models, include maturity warning |
| `limitations` | List of limitations, including outcome maturity status and that scores are not production-validated |
| `approval` | `approved_by`, `approved_at` or null; null while no approved model |

`/rto/model-info` must never return data from the existing product-return model or `/model-info`. Existing `/model-info` is unchanged.

---

## 4. `GET /rto/health`

Always returns `200 OK` with RTO subsystem status only (even when disabled/degraded), so operations can distinguish "RTO disabled" from "API down". Existing `/health` stays unchanged.

```json
{
  "service": "retra-rto",
  "status": "disabled",
  "model_loaded": false,
  "model_version": null,
  "contract_version": "rto-contract-v1",
  "model_status": null,
  "detail": "RTO prediction is disabled. No approved RTO model is configured."
}
```

| `status` | Meaning |
|---|---|
| `disabled` | RTO feature off (`RTO_ENABLED=false`, proposed default until implementation approval) |
| `degraded` | Enabled but model cannot load/validate, or model status is not allowed to serve |
| `ok` | Enabled, loaded, validated, and serving policy allows predictions |

`detail` must not contain model file paths/stack traces or PII. Health must not load or touch the existing product-return model.

---

## 5. Error envelope and status codes

All RTO errors use:

```json
{
  "detail": "Human-readable summary, or a list of field errors for 422",
  "error_code": "VALIDATION_ERROR",
  "request_id": "req_01J..."
}
```

For 422, `detail` is a list of `{loc, msg, type}` entries (same shape as FastAPI/Pydantic validation detail used by the existing frontend parser); `error_code` and `request_id` are top-level additions in the RTO subsystem. No stack traces, internal paths, SQL, model coefficients or customer data in errors.

| HTTP | `error_code` | When |
|---:|---|---|
| 400 | `MALFORMED_REQUEST` | Invalid JSON / bad request syntax |
| 413 | `REQUEST_TOO_LARGE` | Body exceeds configured limit (suggested 16 KB) |
| 415 | `UNSUPPORTED_MEDIA_TYPE` | Content type is not `application/json` |
| 422 | `VALIDATION_ERROR` | Schema, range, type, required-field, extra-field, currency or closed-enum violation (for example non-COD `payment_method`) |
| 422 | `UNSUPPORTED_CATEGORY` | Valid canonical category value but the model version has no fallback mapping for it (misconfiguration; should be prevented by metadata checks) |
| 429 | `RATE_LIMITED` | Gateway rate limit exceeded (future) |
| 503 | `RTO_DISABLED` | RTO subsystem disabled by configuration |
| 503 | `RTO_MODEL_UNAVAILABLE` | Enabled but no approved/configured model loaded, or startup validation failed |
| 500 | `INTERNAL_ERROR` | Unexpected server error; generic message + `request_id` |

Never return a score on any error path. Never fall back to the product-return model or `/predict`. No automatic retry that changes the model version.

---

## 6. Versioning rules

1. `contract_version` = `rto-contract-v1`. Any breaking request/response change (new required field, changed enum meaning/allowed values removal, changed error/response shape, new target meaning) requires `rto-contract-v2`. Adding optional response fields or new optional request fields that the model version ignores/declares can be additive within v1, but must still be documented and echoed in metadata; prefer version bump for clarity.
2. `model_version` is independent (for example `rto-cod-v0.1.0`) and immutable; each version's metadata pins the contract version it implements, its feature list, category mapping and threshold. Predictions echo both versions.
3. `/rto/model-info` describes the active version. The service must refuse to start/serve if the loaded model's metadata contract version, feature list, category levels or fallback configuration does not match the router/schema expectations (Section 7).
4. Thresholds are part of model version configuration, selected on validation data (never a hard-coded 0.5, never a request parameter). A threshold change without retraining is a configuration change that must be recorded in metadata/audit log and reported in `threshold_used`.
5. Raw `risk_score` values are not comparable across model versions.

---

## 7. Isolation from the product-return model (MUST)

The RTO subsystem must be structurally incapable of loading or calling the existing product-return model or route:

1. **Separate service class** (`RtoModelService`) with its own config paths (`RTO_MODEL_DIR`/`RTO_MODEL_VERSION`, `RTO_ENABLED`), never `ModelService` or `settings.model_path`.
2. **Separate artefact directory** (`backend/rto_models/<version>/`) with required `metadata.json`; do not auto-load from `backend/models/` or `backend/ml/outputs/models/`.
3. **Startup validation** must fail closed if any RTO marker is missing or mismatched:
   - `model_name == "retra-cod-rto"` (or registered RTO name);
   - `target.name == "cod_rto"` and target definition includes completed RTO vs confirmed delivery; reject `target = "returned"` (product-return);
   - `contract_version` matches the router's contract;
   - `feature_list` exactly equals the model's expected features (no `customer_age`, `past_return_rate`, `product_category`, etc. from the product-return model);
   - artefact SHA-256 matches metadata;
   - status/serving policy permits serving (no `approved` claim for exploratory models).
   If any check fails: log reason internally, `/rto/health` → `degraded`, `/predict/rto` → 503 `RTO_MODEL_UNAVAILABLE`; existing product-return routes stay healthy.
4. **No shared request/response models** (`RtoPredictionRequest/Response` separate from `PredictionRequest/Response`); no reuse of existing `PredictionResponse` field names like `return_risk_score` or `predicted_label = returned`.
5. **No fallback path**: no try/except that calls the old model. `POST /predict` and `GET /model-info` remain untouched; existing frontend calls stay on them.
6. **Tests** (future implementation) must assert: product-return model file placed in the RTO directory is rejected; existing `/predict`, `/model-info`, `/health` responses and tests are unchanged; disabling RTO leaves the old API unaffected; no route overlap.
7. The RTO endpoint must never accept the product-return request schema (13 features) as valid; strict `extra="forbid"` rejects those fields with 422.

---

## 8. Model status and serving policy

| `model_status` | Serving rule |
|---|---|
| `exploratory` | **Not for real orders.** Only if an explicit internal-testing flag (`RTO_ALLOW_EXPLORATORY=true`) is set in a non-production environment, with `model_status: exploratory` and unrestricted limitation notices. Default: endpoint returns 503. Phase 3 baselines fall here (and are not packaged for serving). |
| `candidate` | Internal/shadow testing only under an approved pilot flag; never automated business action. |
| `approved` | Serving allowed if all startup validations pass; approval recorded with approver/timestamp/evidence (mature data, frozen chronological test, documented threshold). No model has this status today. |

Even an `approved` model's output remains a triage aid; `flagged_for_review` never authorises automatic cancellation/blocking.

---

## 9. Request limits, retries and logging hooks

- Max body size 16 KB (suggested; confirm with merchant); one order per request; no batch endpoint in v1.
- Client retries: safe to retry; each call gets a new `prediction_id`. `order_id` is echoed for correlation; no dedupe guarantee in v1.
- Logging: privacy-safe fields only per `ARCHITECTURE_CONSISTENCY_REVIEW.md` and `PRODUCTION_ARCHITECTURE.md`; no raw customer_key, no PII, no raw text; `request_id`/`prediction_id` for support. Retention requires merchant approval.
- HTTP server hardening (TLS termination, auth gateway, body size limits, timeouts) is deployment-level and outside this contract; no production claims before it exists.

---

## 10. Implementation status

Nothing in this document is implemented. First implementation is limited to schemas, isolated router, startup validation, health/info responses, disabled/no-model 503 behaviour and tests, with **no real model serving and no frontend change**. See `IMPLEMENTATION_READINESS.md`.
