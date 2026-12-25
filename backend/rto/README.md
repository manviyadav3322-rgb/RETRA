# RETRA RTO backend subsystem (foundation, serving disabled)

This folder contains the isolated backend foundation for COD Return-to-Origin (RTO) risk prediction. **It is not an ML deployment.** No approved RTO model trained on verified completed-RTO labels exists, so `POST /predict/rto` always returns HTTP 503 in the default configuration.

The existing product-return API (`/health`, `/model-info`, `/predict`), its model, preprocessing and frontend integration are unchanged.

## Architecture

```
backend/rto/
  __init__.py       package marker
  config.py         RTO-only settings, contract constants, canonical enums/features
  exceptions.py     RtoError (status, error_code, safe detail)
  schemas.py        strict Pydantic request/response/error/health/info models
  features.py       request -> 9 canonical features + warnings (no scoring)
  model_registry.py versioned artefact registry, metadata/integrity checks, loader
  service.py        disabled-by-default state, fail-closed model loading, safe logging
  router.py         RTO-only APIRouter + RTO error envelope/body-limit route class
backend/rto_models/ dedicated model directory (empty; no model bundled)
```

- RTO routes use their own schemas, service, config and model folder. They never import or call `app.model_service.ModelService` or the product-return model.
- `app.main.create_app()` includes the RTO router. Existing routes are unchanged.
- The service only reads the dedicated `backend/rto_models/` folder (or `RTO_MODEL_DIR`). It never reads `backend/models/` or `backend/ml/outputs/models/`.
- Errors from RTO routes use `{detail, error_code, request_id}`. Existing routes keep FastAPI's default error format. `X-Request-ID` is echoed/generated for RTO routes.
- The existing app-level CORS middleware also applies to RTO routes because it is shared; no new origins or CORS changes were added.

## Routes

All RTO routes are documented in `backend/ml/API_CONTRACT_FINAL.md`.

| Method | Path | Default behaviour (serving disabled) |
|---|---|---|
| `POST` | `/predict/rto` | Validates request, then returns `503 RTO_DISABLED`; never returns a score |
| `GET` | `/rto/health` | Always `200`, reports `status: disabled`, no model loaded |
| `GET` | `/rto/model-info` | Returns `503 RTO_DISABLED` until an approved model is loaded |

### Request example (`POST /predict/rto`)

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

Required fields: `order_value`, `order_type`, `order_source`, `district`, `is_cart_order`, `order_from_promotional_event`, `payment_method`. Optional fields: `delivery_charge`, `cod_amount`, `order_id`, `customer_key`, `product_category`, `item_count`, `order_placed_at`, `merchant_currency`, `metadata`. Extra/derived/outcome/history fields return 422.

Canonical categorical values (do not invent others in v1):
- `order_type`: `normal`, `express`, `unknown` (external `unknown` maps to historical training level `Unknown`).
- `order_source`: `android`, `mobile-site`, `desktop`, `other`, `unknown` (v1 does not accept `standard`, `same_day`, `mobile_web`, `ios`, `marketplace`, `social`).
- `district`: trimmed string, 1–64 chars, or literal `unknown`.
- `payment_method`: `cod` only.

Unseen but valid districts (and `other` source) are accepted by schema and mapped through the model version's stored fallback with an `unseen_category_fallback` warning when a model is registered. Invalid input returns 422. Missing `delivery_charge` sets `delivery_charge_missing = 1` and adds `delivery_charge_imputed` when a model runs.

### Default response (503, serving disabled)

```json
{
  "detail": "RTO prediction is disabled. No approved RTO model is configured.",
  "error_code": "RTO_DISABLED",
  "request_id": "req_..."
}
```

No `risk_score`, `flagged_for_review` or `prediction_id` appears in an error response. Response schemas define the future success shape (`risk_score`, never called a probability; `score_semantics` states it is not a probability).

### Health response (always 200)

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

`status` is `disabled` (default), `degraded` (enabled but no valid/approved model loaded), or `ok` (valid allowed model loaded). Health details never include filesystem paths or stack traces.

## Serving-disabled behaviour

- Default: `RTO_ENABLED=false`, `RTO_ALLOW_EXPLORATORY=false`, no `RTO_MODEL_VERSION`. `/predict/rto` returns `RTO_DISABLED`.
- If `RTO_ENABLED=true` but a model is missing/invalid/unapproved, health is `degraded`, `/predict/rto` and `/rto/model-info` return `503 RTO_MODEL_UNAVAILABLE`.
- Even if an exploratory model exists, it is not loaded unless status is `approved`, or `RTO_ALLOW_EXPLORATORY=true` in a non-production internal test environment. No exploratory model is bundled.
- There is no fallback to the product-return model and no threshold query parameter.
- No real predictions have been implemented or enabled for live use; no dummy scores exist.

Environment variables (all RTO-only):

| Variable | Default | Meaning |
|---|---|---|
| `RTO_ENABLED` | `false` | Enables RTO model loading/serving checks |
| `RTO_MODEL_DIR` | `backend/rto_models` | Dedicated RTO model directory |
| `RTO_MODEL_VERSION` | unset | Version folder name to load when enabled |
| `RTO_ALLOW_EXPLORATORY` | `false` | Internal non-production testing only; never for real orders |
| `RTO_MAX_BODY_BYTES` | `16384` | Max POST body size |
| `RTO_MERCHANT_CURRENCY` | `INR` | Expected currency for optional `merchant_currency`; **placeholder needing merchant confirmation** |

## Registering a future approved model

Only after real merchant data with matured terminal outcomes exists, a model is trained and evaluated on the Phase 5 target (`TARGET_DEFINITION.md`), and a product owner/merchant approves it:

1. Create `backend/rto_models/<model_version>/` (for example `rto-cod-v1.0.0`).
2. Put the serialized model at `model.joblib`. Custom classes must live in importable modules under `backend/rto/` or another real package. **Do not** rely on `__main__` classes or shims (the Phase 3 experimental joblib files are not deployable).
3. Add `metadata.json` with:
   - `model_name: "retra-cod-rto"`, `model_version`, `contract_version: "rto-contract-v1"`, `model_status: "approved"` (only after sign-off);
   - `target`: exact `name: "cod_rto"`, `positive_class: "completed_rto"`, `negative_class: "confirmed_delivery"`, `definition_version: "rto-target-v1"`, `description`, `excluded_or_unresolved`;
   - `training`: `market`, `currency` (ISO 4217), `placement_period`, `extracted_at` (with offset), `maturity_verified: true` (required for approved);
   - `feature_list`: exactly the nine canonical features in fixed order from `CANONICAL_FEATURE_SPEC.md`;
   - `category_vocabulary` for `order_type`, `order_source`, `district` with `known_levels`, `value_map`, `fallback_level` (district/order_source fallback required; fallback must be in `known_levels`);
   - `threshold_used` (0–1 exclusive, selected on validation), `score_semantics` (must say "not a probability"), `calibration_status`, `explanation` (or null), `evaluation_summary`, `limitations`;
   - `approval`: `approved_by`, `approved_at` (with offset), optional `evidence` (required for approved);
   - `artefact`: `filename: "model.joblib"` and lowercase `sha256`.
4. Set `RTO_ENABLED=true`, `RTO_MODEL_VERSION=<version>`, and `RTO_MODEL_DIR` if not default.

Registry checks (`model_registry.py`): safe version folder path, metadata schema, exact target tokens (rejects product-return `returned`), exact model name, contract version, exact nine-feature order, category vocabulary/fallback consistency, approved-status requirements (maturity verified + approval + evaluation summary), artefact file inside the version folder, SHA-256 match. On load it rejects objects that do not expose `predict_score`/`predict_proba` or that expect different features (for example the 13-feature product-return pipeline). Any failure keeps serving unavailable and health `degraded`.

## Separate experimental serving path (disabled by default)

The Phase 3 exploratory Logistic Regression baseline can be served through a separate opt-in path without changing production RTO serving:

| Method | Path | Default behaviour |
|---|---|---|
| `GET` | `/rto/experimental/health` | `200`, reports `status: disabled`, `enabled: false` |
| `POST` | `/predict/rto/experimental` | `503 RTO_EXPERIMENTAL_DISABLED` |

Enable for experimentation only with `RTO_EXPERIMENTAL_ENABLED=true`. The backend then hash-checks and loads `backend/ml/outputs/models/logistic_regression.joblib` (SHA-256 `8627992135a33e7b427d0673029da13d940ae0d26cdd7ed89b1b9d635b28684d`), validates its fitted preprocessing and canonical feature order, and returns a real score with `model_status: exploratory`, `experimental: true` and `target: historical_is_rto`.

The model predicts the historical `isRTO` label from the June 2019 Bangladesh dataset. It is not a completed-RTO model, its score is not a calibrated probability, and it is not trained on Indian merchant data. It is for experimentation and demonstration only, not operational order decisions.

The loader provides a temporary compatibility shim for the artefact's serialized `__main__.RareCategoryGrouper` class and restores `__main__` afterwards. It does not retrain or rewrite the model. Missing, tampered or invalid artifacts keep the path degraded and return `503 RTO_EXPERIMENTAL_MODEL_UNAVAILABLE`. It never falls back to the product-return model or the production RTO service. Production RTO routes stay disabled and unchanged.

Additional environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `RTO_EXPERIMENTAL_ENABLED` | `false` | Enables the separate experimental historical-isRTO path |
| `RTO_EXPERIMENTAL_MODEL_PATH` | `backend/ml/outputs/models/logistic_regression.joblib` | Saved Phase 3 experimental artefact |
| `RTO_EXPERIMENTAL_MODEL_SHA256` | `8627992135a33e7b427d0673029da13d940ae0d26cdd7ed89b1b9d635b28684d` | Expected artefact hash |

No experimental performance metric is invented or displayed as production readiness.

## Why experimental models cannot be deployed

- The historical `isRTO` label means "order cancelled after product is already on shipping", not confirmed completed RTO vs confirmed delivery; outcome maturity and terminal status are missing.
- The data is from Bangladesh, June 2019, not Indian COD data.
- Phase 3 models are exploratory, weak, not calibrated, and saved artefacts depend on `__main__.RareCategoryGrouper`.
- Registry checks reject them: wrong target semantics/features, no maturity verification, no approval. Serving them is disabled by default and they are not bundled.

## Logging and privacy

- Logs use Python `logging` (`retra.rto`); no database or external logging service is added.
- Allowed log fields: request ID, prediction ID (on success), timestamp, method/path, HTTP status, duration, error code, model version/status, threshold, flagged flag and warning codes.
- Never logged: names, phone numbers, full addresses, raw customer IDs, `customer_key`, raw `order_id`, district or order values, metadata, raw request bodies.
- Hashing is pseudonymisation, not anonymisation. It does not by itself establish legal compliance. Merchant approval is still required for:
  - which fields may be logged and whether full feature snapshots may be stored;
  - retention period, deletion/erasure process and backups;
  - key custody/rotation if order references or customer keys are later hashed or stored;
  - storage location/data residency and legal basis (for example under India's DPDP Act);
  - any training on logged data or customer-history features (history is not in v1).

## Tests

From the `backend/` folder:

```bash
pip install -r requirements-api.txt
pytest tests -q
```

Run only RTO tests:

```bash
pytest tests/test_rto_api.py tests/test_rto_experimental.py -q
```

## Run the backend

From the `backend/` folder:

```bash
uvicorn app.main:app --reload --port 8000
```

Default state: product-return routes work as before; `/rto/health` reports `disabled`; `/predict/rto` returns 503.

This is a software foundation milestone. It is **not production-ready** and does not provide an RTO prediction service.
