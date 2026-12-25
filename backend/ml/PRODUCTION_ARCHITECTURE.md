# RETRA — Production Architecture Proposal

**Status:** design proposal only. **No backend, frontend, model or route changes were made in this phase.**
**Goal:** let RETRA score COD orders at placement while the existing product-return prototype continues to work unchanged. This document describes a future implementation; nothing here is production-ready.

---

## 1. Current state (inspected)

### Backend (FastAPI)
- `backend/app/main.py` creates one FastAPI app with:
  - `GET /health` — API and model availability.
  - `GET /model-info` — model type, 13 features, target, threshold, validation metrics, limitations.
  - `POST /predict` — customer **product-return** model (Random Forest pipeline `backend/models/best_model.joblib` + `preprocessor.joblib`).
- `ModelService` loads the saved pipeline and metadata, validates feature names and category levels at startup, and keeps the API up if loading fails (`/health` reports degraded).
- `PredictionRequest` is strict (`extra="forbid"`, numeric ranges and `Literal` enums); validation errors return FastAPI 422 with field details.
- `PredictionResponse` returns `predicted_class`, `predicted_label`, `return_risk_score`, `threshold_used`, `score_note`, `limitation_notice`.
- Config is environment-driven (`RTO_RETURN_THRESHOLD`, `RTO_CORS_ORIGINS`).
- The product-return model's notices explicitly state it predicts customer product returns, **not COD RTO**.

### Frontend (Next.js 16 / React 19)
- Routes: `/` (landing), `/analyse` (13-field form for product-return model), `/result/[ref]`, `/history`.
- `frontend/src/lib/api.ts` calls `/health`, `/model-info`, `/predict` via `NEXT_PUBLIC_API_BASE_URL` (same-origin `/api` proxy optional via `next.config.ts`).
- Prediction history is stored in the browser (`rtoshield.prediction-history.v1` local storage); no server-side prediction store.
- UI text already tells users the current model predicts product returns and is experimental.

### RETRA modelling artefacts (separate from the served model)
- `backend/audit/` (Phase 1), `backend/ml/` (Phases 2–5), exploratory baselines in `backend/ml/outputs/models/`.
- These are **not** loaded by the API. The saved baseline `.joblib` files currently reference `RareCategoryGrouper` in `__main__`, so they are not portable load targets as-is.
- Outcome maturity is unresolved; no RTO model is approved for serving.

### Decision
**Do not modify or replace `/predict`, the existing model or the current frontend.** RETRA RTO is a separate subsystem with its own route prefix, schemas, service, artefacts and metadata. The existing product-return prototype keeps working exactly as it does now.

---

## 2. Proposed API surface (future)

| Route | Purpose | Notes |
|---|---|---|
| `POST /predict/rto` | Score one COD order at placement | New endpoint; no conflict with existing `POST /predict`. Schema per `DATA_CONTRACT.md`. |
| `GET /rto/model-info` | Describe the active RTO model, contract version, features, threshold, maturity status, limitations | Existing `/model-info` is untouched. |
| `GET /rto/health` | RTO subsystem health: service enabled, model loaded, contract version, model status | Existing `/health` stays unchanged so existing callers and tests keep working. |

- Existing endpoints remain byte-for-byte compatible.
- Authentication/authorisation is required for merchant use (API keys or signed requests per merchant); the prototype currently has none. Add at the gateway or middleware layer in the future, not by changing `/predict`.
- CORS: keep existing origins; `/predict/rto` is intended for server-to-server calls from merchant backends, not direct browser calls. Keep it out of CORS unless approved.

### 2.1 Request and response models (design level)

The request schema follows `DATA_CONTRACT.md` (`RtoPredictionRequest`): strict Pydantic model with `extra="forbid"`, enum types, explicit ranges, `payment_method: Literal["cod"]`, optional fields as nullable. Response (`RtoPredictionResponse`): `prediction_id`, `order_id`, `contract_version`, `model_name`, `model_version`, `model_status`, `prediction_timestamp`, `risk_score`, `threshold_used`, `flagged_for_review`, `score_semantics`, optional `risk_band`, `explanation`, `warnings`, `limitations`, `ignored_fields`.

Key rules:
- Response field `risk_score` is a 0–1 ranking score, never named `probability`.
- No field may imply a cancellation decision.
- Every response echoes the exact `model_version` and `contract_version`.
- Error bodies use one consistent shape (see Section 5).

---

## 3. Proposed code layout (future, not created now)

```
backend/
  app/                       # existing product-return API — UNCHANGED
  rto/                       # new, isolated RETRA RTO subsystem (future)
    __init__.py
    router.py                # /predict/rto, /rto/model-info, /rto/health
    schemas.py               # RtoPredictionRequest, RtoPredictionResponse, errors
    model_service.py         # RtoModelService (own loader/validator, separate from ModelService)
    preprocessing.py         # RareCategoryGrouper etc. as an IMPORTABLE module
    logging.py               # privacy-safe prediction logging
  rto_models/
    manifest.json            # active/pinned version + status
    rto-cod-v0.1.0/          # immutable artefact directory
      model.joblib
      metadata.json
      evaluation_report.md
      feature_policy.md
  ml/                        # existing data/experiment workflow (Phases 1–5)
```
- `create_app()` would include the RTO router when the feature is enabled. Until then, no code changes.
- Keeping `RareCategoryGrouper` in an importable module fixes the Phase 4 portability issue. Saved pipelines must not rely on `__main__`.

---

## 4. Model versioning, loading and validation

### 4.1 Versioned artefact directory

Each model version is immutable and self-describing:

```
rto_models/rto-cod-v0.1.0/
  model.joblib                # full pipeline: preprocessing + classifier
  metadata.json
```

`metadata.json` (required fields):

| Field | Example / rule |
|---|---|
| `model_version` | `rto-cod-v0.1.0` (semantic; never reused or overwritten) |
| `contract_version` | `rto-contract-v1` |
| `model_status` | `exploratory` / `candidate` / `approved`; serving only allowed per policy flag |
| `model_type` | for example `LogisticRegression` |
| `feature_list` | exact ordered list of feature names the pipeline consumes |
| `derived_features` | rules for indicators (for example `zero_order_value`, `delivery_charge_missing`) |
| `category_maps` | canonical enums and training-time rare-level mapping version |
| `training_period` | start/end placement dates, extraction timestamp, snapshot ID |
| `target_definition` | `is_rto = 1` RTO completed vs `0` delivered (reference to `TARGET_DEFINITION.md`) |
| `threshold` | validated threshold from validation data (not 0.5 by default) and selection note |
| `calibration` | `none` unless genuinely validated; response must say uncalibrated |
| `metrics_reference` | path/hash of validation report; no fake metrics |
| `explanation` | method/version or null |
| `artifact_sha256` | hash of `model.joblib` and metadata |
| `trained_at` / `approved_at` / `approved_by` | required for status changes |
| `code_version` | git commit / training script version |

### 4.2 Loading strategy

- A new `RtoModelService` loads the model pinned by configuration (`RTO_MODEL_VERSION` or `RTO_MODEL_DIR`), not "the newest file". On startup:
  1. Resolve the pinned version directory; load manifest and metadata.
  2. Verify artifact hash, `contract_version` match with the API router.
  3. Verify the model is a scikit-learn `Pipeline` with expected steps and classes `[0, 1]`.
  4. Verify the pipeline's expected input columns equal `feature_list` exactly (same names, no identifier/timestamp/target columns).
  5. Verify category levels/maps and any derived-feature definitions are consistent with the contract/schema.
  6. Check `model_status` and serving policy; in normal operation, refuse to serve `exploratory` models (or only serve behind an explicit internal-testing flag with extra notice).
- On any failure: mark RTO service unavailable, record reason for `/rto/health`, return 503 for `/predict/rto`; **the existing product-return API must continue to load and serve normally**.
- Hot reload is not required initially; a restart with a new pinned version is safer. If reload is added later, swap atomically and keep old version until the new one passes validation.
- Rollback = change pinned version and restart; old immutable versions remain available.
- Never load a model from an untrusted or user-supplied path.

### 4.3 Preprocessing and prediction path

- All learned preprocessing stays inside the saved pipeline (training-fit imputation, scaling, rare grouping, one-hot). The service must not compute scaling/imputation/grouping from live requests.
- Deterministic derived indicators (for example `zero_order_value = (order_value == 0)`) are computed from validated request fields before calling the pipeline and then verified against metadata rules.
- Request data is converted to a one-row DataFrame with exact column names/types; prediction is `predict_proba` positive class, rounded for display only.
- Threshold comparison is `score >= metadata.threshold`; it is a triage flag, not a cancellation rule.
- Explanations (if enabled) must come from the same fitted pipeline and transformation actually used; if computing reliable attributions is not possible, return `explanation: null`.
- Idempotency: if `order_id` is supplied, the caller may retry safely; logging records the latest prediction id. Do not treat repeated scoring as new orders for monitoring.

---

## 5. Error handling and failure modes

| Situation | HTTP status | Behaviour |
|---|---|---|
| Malformed JSON / wrong content type | 400 / 415 | Clear message; no stack trace. |
| Schema violation (missing required field, wrong type, out of range, non-COD payment, unknown enum, future timestamp, `cod_amount > order_value`, extra field) | **422** | Field-level errors `{loc, msg, type}` matching existing FastAPI style. No score returned. |
| Payload too large | 413 | Request size limit at gateway/middleware. |
| RTO feature disabled or model not approved | 503 | `detail`: "RTO prediction is not available. No approved model is configured." Do not fall back to the product-return model. |
| Model loading/validation failure | 503 for `/predict/rto`, degraded `/rto/health` | Existing API unaffected. |
| Unexpected internal error | 500 | Generic message + `request_id`; details only in server logs, no model artefacts or PII. |
| Timeout/overload | 429 / 503 | Rate limiting and bounded concurrency at the gateway. |
| Missing/unknown optional fields | 200 with warning | Score returned with `warnings` and `ignored_fields` as applicable. |

- Never silently substitute the product-return model when the RTO model is unavailable.
- Never return a score with `model_status: approved` unless approval was actually recorded.
- Every error response includes a `request_id` for support; no raw customer data in logs.

---

## 6. Prediction logging and privacy

Purpose: debugging, drift monitoring, latency, audit, and later linking to matured outcomes. Do not store personal data unnecessarily.

**Proposed log record (per call):**
- `prediction_id`, `request_id`, server `prediction_timestamp`, `model_version`, `contract_version`, `model_status`
- `merchant_id` (opaque), `order_ref_hashed` (HMAC of `order_id`, not plain if avoidable)
- feature snapshot needed for drift/audit (for example category values, order value bucket, district canonical code) — **pseudonymous only**
- `risk_score` (or bucket), `threshold_used`, `flagged_for_review`, `warnings`, `ignored_fields`, `latency_ms`, error code if failed
- `customer_key` **not logged in plain**; not needed for prediction logs

**Do not log:** names, phone numbers, email addresses, full street addresses, payment credentials, raw IP addresses, free-text notes, raw customer identifiers.

**Storage rules (to agree with merchant):**
- Separate prediction log store from merchant order data; restricted access; encryption at rest; retention window (for example 90–180 days, merchant decision).
- Store feature snapshot only if needed for drift and if merchant approves; otherwise store aggregates in metrics instead.
- Later outcome linking for label monitoring uses a secure tokenised join key in a restricted store, not the public log.
- No training on logged production requests without explicit approval, privacy review and mature labels. Prediction logs alone do not contain ground truth.
- Compliance: Indian DPDP Act and merchant contracts need merchant/legal review; data minimisation, purpose limitation, retention, grievance/erasure process.

---

## 7. Frontend and coexistence

- **Now / this phase:** frontend unchanged. Current pages keep using the product-return `/predict` with its existing notices: this is a customer-return prototype, not COD RTO.
- **Later (separate phase):** add a distinct RETRA COD RTO view/route only when a candidate model exists and is approved for internal testing. Do not reuse the 13-field product-return form or label the same UI as RTO.
- The RTO UI should display: model version, contract version, `risk_score` labelled as an experimental ranking score (not a probability), threshold and `flagged_for_review` state, warnings (unseen category/imputation), limitations, and the fact that it predicts RTO only for COD orders.
- If both models are shown, they must be clearly separated ("Product-return prototype" vs "COD RTO experimental") and must call different endpoints. Never let one model's score be displayed under the other's target label. `/rto/model-info` and existing `/model-info` provide different metadata; UI must fetch the correct one.
- Browser local history is suitable only for the prototype; real merchant use needs server-side audit logging per Section 6, not localStorage.

---

## 8. Testing and monitoring plan (future)

- **Contract tests:** valid payload, missing required fields, extra fields, each enum boundary, non-COD rejected, non-finite numbers, future timestamp, zero-value order, missing delivery charge, unseen category fallback warning, `cod_amount > order_value`.
- **Model service tests:** valid artefact loads; corrupted hash/feature mismatch/category mismatch/unapproved status fails closed with 503 while existing API stays healthy.
- **Leakage tests:** no identifier/outcome/confirmation fields in the model pipeline; server does not refit preprocessing; future customer-history tests from `CUSTOMER_HISTORY_DESIGN.md` if history is added.
- **Isolation tests:** existing `/predict`, `/model-info`, `/health` responses and existing test suite unchanged.
- **Monitoring (after any approved pilot):** request volume, error rates, latency, score distribution by model version, feature missingness, unseen-category rate, drift vs training reference, and — when matured outcomes arrive — calibration/recall/precision on real cohorts by placement period. Alert on outcome maturity/unresolved rate. A drift alarm does not retrain automatically; retraining needs data approval and version bump.
- No monitoring claims are possible before real order traffic exists.

---

## 9. What is explicitly NOT being done

- No change to `/predict`, `/model-info`, `/health`, `ModelService`, schemas, existing models, `preprocessing.py`, or frontend files.
- No connection of Phase 3 exploratory baselines to the API.
- No deployment of the RTO endpoint, no claims of production readiness, no fake model performance.
- No creation of `backend/rto/` yet; this is a design document for a future approved implementation phase.

---

## 10. Decisions needed from the merchant / owner

1. Whether `/predict/rto` will be integrated server-to-server via API key/signed requests, and from which systems (shop platform, OMS, ERP).
2. Merchant identifier/tenant model: single merchant per deployment or multi-tenant? This affects config, logging and model scoping.
3. Minimum serving latency, timeout, retry and idempotency requirements.
4. Required authentication/authorisation and network boundary.
5. Prediction log retention, allowed fields, legal/consent review, and data residency.
6. Whether explanations are required in release 1 and which method is acceptable.
7. Whether a future RTO screen should be added to this frontend, or served by the merchant's own system calling the API.
8. Approval gates: who declares a model `approved`; what evidence is required (matured data, frozen chronological test, documented threshold, sign-off).
