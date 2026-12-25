# RETRA — Phase 8.3: Experimental Prediction Quality & Robustness Audit

> **Audit scope:** the opt-in experimental COD RTO serving path only. No model was trained, refitted or modified. No frontend or backend product behaviour was changed in this phase. The saved model predicts the historical `isRTO` label (Bangladesh, June 2019), is **not** a completed-RTO model, is **not** calibrated, and is **not** trained on Indian merchant data.

**Date:** 2026-12-25
**Reproducible audit script:** `backend/ml/audit_experimental_serving.py`
**Run command:** `python3 backend/ml/audit_experimental_serving.py`
**Audit result:** no functional defect found within this scope. The implementation passes the feature, inference, validation, repeatability, frontend and isolation checks below. Known limitations are recorded in Section 10.

---

## 1. Model artifact identity and SHA-256

| Item | Value |
|---|---|
| Artifact path | `backend/ml/outputs/models/logistic_regression.joblib` |
| Filename | `logistic_regression.joblib` |
| Size | 6,571 bytes |
| SHA-256 | `8627992135a33e7b427d0673029da13d940ae0d26cdd7ed89b1b9d635b28684d` |
| Expected SHA-256 (config) | same as above |
| Hash matches | yes |
| Model version label | `phase3-logreg-historical-rto-v0.1.0` |
| Model status label | `exploratory` |
| Classifier | scikit-learn `LogisticRegression` |
| Pipeline steps | `preprocessor` → `model` |

The artifact is the saved Phase 3 exploratory baseline. Its hash is checked before deserialization. A wrong hash returns `artifact_integrity_failed`; a missing file returns `artifact_missing`. The loader still provides the temporary compatibility shim for the serialized `__main__.RareCategoryGrouper` class and restores `__main__` afterwards. It does not refit or rewrite the artifact.

---

## 2. Feature and preprocessing verification

The API preparation logic was compared feature by feature against independent feature construction from the saved pipeline's fitted encoder levels.

| Check | Result |
|---|---|
| API feature values equal independent canonical feature values for tested cases | Pass |
| Prepared feature keys in exact canonical order | Pass |
| Pipeline input `feature_names_in_` equals canonical 9-feature order | Pass |
| All 9 canonical features supplied | Pass |
| No extra frontend-only fields in the request | Pass |
| No target, customer identifier, order identifier or post-order field is a model feature | Pass |
| Optional fields `order_id`, `customer_key`, `product_category`, `item_count`, `cod_amount`, `order_placed_at`, `merchant_currency`, `metadata` do not change the score | Pass (baseline and metadata case both `0.436732`) |
| Ignored optional fields reported honestly | `ignored_fields`: `cod_amount`, `product_category`, `item_count`, `customer_key` |
| PII-like extra fields (`customer_name`, `phone`, `address`) rejected | Pass — `422` |
| Target/derived extra fields (`is_rto`, `zero_order_value`, `delivery_charge_missing`, `risk_score`, `threshold_used`) rejected | Pass — `422` |

### Fitted preprocessing inside the saved pipeline

| Part | Observed fitted state |
|---|---|
| Numeric columns | `order_value`, `delivery_charge` |
| Numeric pipeline | `SimpleImputer(strategy="median")` → `StandardScaler` |
| Imputer training medians | `[250.0, 55.0]` |
| Scaler training mean | `[348.8923750456, 37.3221452025]` |
| Scaler training scale | `[443.4298483101, 25.3544342315]` |
| Binary columns | `zero_order_value`, `delivery_charge_missing`, `is_cart_order`, `order_from_promotional_event` |
| Categorical columns | `order_type`, `order_source`, `district` |
| Categorical pipeline | `RareCategoryGrouper(min_count=20, other_label="Other")` → `OneHotEncoder(handle_unknown="ignore")` |
| Grouper fitted columns | `order_type`, `order_source`, `district` |
| One-hot categories | order_type 3; order_source 5; district 39 |
| API vocabulary equals fitted one-hot categories | Pass |

The API does not apply a second numeric scale or imputation. It only performs the documented canonical feature derivation and category mapping before calling the saved pipeline:

- `zero_order_value = 1` iff `order_value == 0`
- `delivery_charge_missing = 1` iff `delivery_charge` is absent/null
- `order_type`: `unknown → Unknown`; `normal` and `express` unchanged
- `order_source`: known canonical values pass through; `other`/unseen → `Other` with `unseen_category_fallback` warning
- `district`: fitted district names pass through; unseen values and literal `unknown` → `Other` with `unseen_category_fallback` warning

Missing `delivery_charge` produces `delivery_charge: None`, `delivery_charge_missing: 1`, and warning `delivery_charge_imputed`. The saved pipeline performs the median imputation itself.

---

## 3. Direct-model versus API score comparisons

Direct inference means loading the saved joblib pipeline independently and calling `predict_proba` on the same feature values. The API returns scores rounded to 6 decimal places, so the expected maximum difference is about `5e-7`.

### Selected feature-mapping cases

| Case | Prepared warning codes | API score | Direct score | Absolute difference |
|---|---|---:|---:|---:|
| Baseline | — | 0.436732 | 0.436732463 | 4.63e-07 |
| All unseen fallback + missing delivery | `unseen_category_fallback` ×2, `delivery_charge_imputed` | 0.112989 | 0.112988510 | 4.90e-07 |
| Zero value + missing delivery | `delivery_charge_imputed` | 0.654888 | 0.654887529 | 4.71e-07 |

### Full Phase 3 validation comparison

| Comparison | Rows | Maximum absolute difference |
|---|---:|---:|
| Direct saved pipeline vs `validation_predictions.csv` | 2,716 | `0.0` |
| Experimental API service (`prepare_features` + saved pipeline) vs `validation_predictions.csv` | 2,716 | `4.99782e-07` |
| Experimental HTTP endpoint sample vs `validation_predictions.csv` | 25 | `4.99159e-07` |

All 2,716 API service scores match the original Phase 3 validation predictions within the 6-decimal output rounding. No row exceeded `1e-6`.

---

## 4. Actual input/output experiment table

Reference baseline: `order_value=1299`, `delivery_charge=65`, `order_type=normal`, `order_source=mobile-site`, `district=Dhaka`, `is_cart_order=true`, `order_from_promotional_event=false`, `payment_method=cod`.

The `Δ logit` column is the change in the saved logistic model's linear predictor from the baseline, computed directly from the saved pipeline. It explains score direction and size. It is not a causal effect.

| Case | Input change | API score | Direct score | Abs diff | Changed vs baseline | Δ logit | Warnings |
|---|---|---:|---:|---:|---|---:|---|
| baseline | none (reference) | 0.436732 | 0.436732463 | 4.63e-07 | — | 0.000000 | — |
| order_value=0 | order_value: 1299 -> 0 | 0.699624 | 0.699624147 | 1.47e-07 | yes | 1.099943 | — |
| order_value=0.01 | order_value: 1299 -> 0.01 | 0.438473 | 0.438473006 | 6.27e-09 | yes | 0.007072 | — |
| order_value=250 | order_value: 1299 -> 250 | 0.438138 | 0.438137920 | 7.96e-08 | yes | 0.005711 | — |
| order_value=5000 | order_value: 1299 -> 5000 | 0.431782 | 0.431782092 | 9.22e-08 | yes | -0.020150 | — |
| delivery_charge omitted | delivery_charge: omitted | 0.421250 | 0.421250468 | 4.68e-07 | yes | -0.063208 | delivery_charge_imputed |
| delivery_charge=0 | delivery_charge: 65 -> 0 | 0.339553 | 0.339552793 | 2.07e-07 | yes | -0.410854 | — |
| delivery_charge=25 | delivery_charge: 65 -> 25 | 0.375834 | 0.375834411 | 4.11e-07 | yes | -0.252833 | — |
| delivery_charge=75 | delivery_charge: 65 -> 75 | 0.452339 | 0.452338738 | 2.62e-07 | yes | 0.063208 | — |
| order_type=express | normal -> express | 0.472664 | 0.472663580 | 4.20e-07 | yes | 0.144979 | — |
| order_type=unknown | normal -> unknown | 0.395260 | 0.395259795 | 2.05e-07 | yes | -0.170822 | — |
| order_source=android | mobile-site -> android | 0.465916 | 0.465915793 | 2.07e-07 | yes | 0.117885 | — |
| order_source=desktop | mobile-site -> desktop | 0.592423 | 0.592422620 | 3.80e-07 | yes | 0.628423 | — |
| order_source=other | mobile-site -> other | 0.302830 | 0.302830200 | 2.00e-07 | yes | -0.579423 | unseen_category_fallback |
| order_source=unknown | mobile-site -> unknown | 0.719049 | 0.719049055 | 5.51e-08 | yes | 1.194183 | — |
| district=Chittagong City | Dhaka -> Chittagong City | 0.346963 | 0.346962516 | 4.84e-07 | yes | -0.377984 | — |
| district=Khulna City | Dhaka -> Khulna City | 0.459574 | 0.459573578 | 4.22e-07 | yes | 0.092374 | — |
| district=Mymensingh | Dhaka -> Mymensingh | 0.356056 | 0.356055706 | 2.94e-07 | yes | -0.338091 | — |
| district=Pune | Dhaka -> Pune | 0.203754 | 0.203753555 | 4.45e-07 | yes | -1.108564 | unseen_category_fallback |
| district=unknown | Dhaka -> unknown | 0.203754 | 0.203753555 | 4.45e-07 | yes | -1.108564 | unseen_category_fallback |
| is_cart_order=false | true -> false | 0.402240 | 0.402239805 | 1.95e-07 | yes | -0.141707 | — |
| order_from_promotional_event=true | false -> true | 0.465416 | 0.465416483 | 4.83e-07 | yes | 0.115879 | — |
| combination_A | order_value 0; delivery omitted; express; android; Khulna City; non-cart; promo | 0.752448 | 0.752447893 | 1.07e-07 | yes | 1.366145 | delivery_charge_imputed |
| combination_B | order_value 4999.99; delivery 0; unknown; desktop; Mymensingh; promo | 0.389349 | 0.389349211 | 2.11e-07 | yes | -0.195615 | — |
| combination_C | order_value 199; delivery 35; normal; unknown source; Noakhali; non-cart; promo | 0.175301 | 0.175301248 | 2.48e-07 | yes | -1.294078 | — |

All 25 cases returned HTTP 200 and all API scores matched direct inference within `4.85e-07`. Score changes follow the saved model's fitted logit changes. For example, changing only `order_value` near typical values changes the score only slightly because its standardized coefficient is close to zero, while `zero_order_value` and several categorical levels have larger fitted coefficients. This is expected for the saved Logistic Regression pipeline.

### Boundary and extreme values

| Case | Status | Score | Notes |
|---|---|---:|---|
| `order_value=0` | 200 | 0.699624 | `zero_order_value=1` |
| `order_value=0.01` | 200 | 0.438473 | valid 2 decimals |
| `order_value=999999999.99` | 200 | 0.000000 | extreme value saturates |
| `order_value=1e6` | 200 | 0.003362 | outside training range |
| `order_value=1e12` | 200 | 0.000000 | saturates |
| `order_value=1e100` | 200 | 0.000000 | saturates |
| `order_value=1e308` | 200 | 0.000000 | finite, saturates; no NaN/inf |
| `delivery_charge=null` | 200 | 0.421250 | `delivery_charge_imputed`; equals omitted case |
| `delivery_charge` omitted | 200 | 0.421250 | same as null |
| `delivery_charge=0` | 200 | 0.339553 | valid boundary |
| `delivery_charge=1e100` | 200 | 1.000000 | saturates |
| `delivery_charge=1e308` | 200 | 1.000000 | finite, saturates; no NaN/inf |
| District 64 characters | 200 | 0.203754 | accepted, fallback to `Other` with warning |
| District 65 characters | 422 | — | rejected |
| `district` trimmed `"  Dhaka  "` | 200 | 0.436732 | equals baseline |
| Optional metadata + ignored fields | 200 | 0.436732 | equals baseline; `customer_key` and `metadata` not echoed |
| `merchant_currency=USD` | 422 | — | mismatch with configured `INR` |

`delivery_charge: null` and omitted `delivery_charge` produced the same score and warning.

### Unknown but valid categories

| Case | Status | Mapped model value | Warning | Score |
|---|---|---:|---|---:|
| `order_type=unknown` | 200 | `Unknown` | — | 0.395260 |
| `order_source=unknown` | 200 | `unknown` | — | 0.719049 |
| `order_source=other` | 200 | `Other` | `unseen_category_fallback` | 0.302830 |
| `district=Pune` | 200 | `Other` | `unseen_category_fallback` | 0.203754 |
| `district=unknown` | 200 | `Other` | `unseen_category_fallback` | 0.203754 |
| District 64 characters | 200 | `Other` | `unseen_category_fallback` | 0.203754 |

All mapped values and warnings match the documented vocabulary rules.

---

## 5. Invalid-input test results

All 46 invalid JSON request cases returned the expected rejection status with no `risk_score`, no prediction ID and no model call.

| Group | Cases | Observed result |
|---|---:|---|
| Missing required field (all 7 required fields) | 7 | `422 VALIDATION_ERROR`, field reported |
| Invalid types / empty / control characters | 11 | `422 VALIDATION_ERROR` |
| Negative values, 3 decimals, `cod_amount > order_value` | 6 | `422 VALIDATION_ERROR` |
| Unsupported payment methods (`prepaid`, `card`, `COD`) | 3 | `422 VALIDATION_ERROR` |
| Unsupported categories (`standard`, `same_day`, `Normal`, `ios`, `mobile_web`, `Android`) | 6 | `422 VALIDATION_ERROR` |
| Extra/derived/target/PII fields (`zero_order_value`, `delivery_charge_missing`, `is_rto`, `risk_score`, `threshold_used`, `customer_name`, `phone`, `address`, `history`) | 9 | `422 VALIDATION_ERROR` |
| Metadata and other validation (`metadata` >10 keys, nested metadata, timestamp without offset, invalid currency) | 4 | `422 VALIDATION_ERROR` |

Additional transport and non-finite checks:

| Case | Status | Error code |
|---|---:|---|
| Malformed JSON | 400 | `MALFORMED_REQUEST` |
| `Content-Type: text/plain` | 415 | `UNSUPPORTED_MEDIA_TYPE` |
| Oversized body | 413 | `REQUEST_TOO_LARGE` |
| JSON `1e400` | 422 | `VALIDATION_ERROR` |
| JSON `NaN` | 422 | `VALIDATION_ERROR` |
| JSON `Infinity` | 422 | `VALIDATION_ERROR` |

No invalid case returned HTTP 500. Error responses use the RTO error envelope with a request ID and do not include a score.

---

## 6. Repeatability results

Identical valid baseline input submitted 5 times to `POST /predict/rto/experimental`:

| Run | HTTP status | Score | Prediction ID |
|---|---:|---:|---|
| 1 | 200 | 0.436732 | unique |
| 2 | 200 | 0.436732 | unique |
| 3 | 200 | 0.436732 | unique |
| 4 | 200 | 0.436732 | unique |
| 5 | 200 | 0.436732 | unique |

- All five scores were identical: pass.
- All five prediction IDs were unique: pass.
- All scores were finite and in `[0, 1]`: pass.
- Evaluation is deterministic for identical inputs: pass.

---

## 7. Score distribution observations

Scores are positive-class outputs from `predict_proba(frame)[:, 1]`. The classifier classes are `[0, 1]`, and the historical target is `isRTO = 1`. The API returns the index-1 score (positive historical `isRTO` class), not index 0.

Phase 3 validation rows (2,716 rows, model input features from `rto_features.csv`):

| Statistic | API scores (rounded to 6 dp) | Phase 3 CSV (`logistic_regression`) |
|---|---:|---:|
| Rows | 2,716 | 2,716 |
| Minimum | 0.030168 | 0.0301677... |
| 5th percentile | 0.11289175 | — |
| Median | 0.3155305 | 0.3155306... |
| Mean | 0.30135855 | 0.30135856... |
| 95th percentile | 0.4920085 | — |
| Maximum | 0.681526 | 0.6815259... |
| Unique score values | 2,068 | — |
| All finite | yes | yes |
| All in `[0, 1]` | yes | yes |
| Rows with `unseen_category_fallback` warning | 443 | — |

The API distribution matches the original Phase 3 validation predictions: maximum absolute difference `4.99782e-07`, consistent with 6-decimal rounding. No input produced NaN or infinite output. Extreme finite amounts saturated to `0.0` or `1.0` as described in Section 10.

Scores are **not** calibrated probabilities. Mean validation score (~0.301) is about twice the validation `isRTO` rate (~0.154), consistent with the Phase 3/4 diagnostics. No confidence score, risk band or arbitrary high/medium/low threshold is added by the experimental API or UI.

---

## 8. Frontend verification

Live browser checks used the existing `/analyse` page with the production build served through `/api` to the FastAPI backend with `RTO_EXPERIMENTAL_ENABLED=true`. The page was not redesigned.

> **Later UI placement update:** after this audit, the experimental notice and production status card were moved off the Analyse page and the experimental note was removed from the landing page. The full experimental notice, historical-label explanation, model identity, SHA-256 hash and service status now appear on the History page. The Analyse form still labels the returned result as **Experimental historical RTO risk score** and shows the API's experimental notice in the result. The prediction, experiment, robustness and isolation results below did not change.

### Real orders submitted through the form

| Order | Entered values | Captured request payload | API response score | Displayed score |
|---|---|---|---:|---:|
| 1 | value 1299; delivery 65; Dhaka; Normal; Mobile site; cart yes; promo no | `order_value=1299`, `delivery_charge=65`, `order_type=normal`, `order_source=mobile-site`, `district=Dhaka`, `is_cart_order=true`, `order_from_promotional_event=false`, `payment_method=cod` | 0.436732 | 0.437 |
| 2 | value 0; delivery blank; Pune; Express; Android; cart no; promo yes | no `delivery_charge` key; `order_value=0`, `order_type=express`, `order_source=android`, `district=Pune`, `is_cart_order=false`, `order_from_promotional_event=true`, `payment_method=cod` | 0.477708 | 0.478 |
| 3 | value 4999.99; delivery 0; Chittagong City; Unknown; Desktop; cart yes; promo yes | `delivery_charge=0`, `order_value=4999.99`, `order_type=unknown`, `order_source=desktop`, `district=Chittagong City`, `is_cart_order=true`, `order_from_promotional_event=true`, `payment_method=cod` | 0.379907 | 0.380 |

- Captured payloads match the entered form values exactly. No extra frontend-only fields were sent. Blank delivery charge was omitted.
- Displayed scores equal the actual API `risk_score` rounded to 3 decimal places. No score is generated by the frontend.
- Order 2 displayed API warnings for unseen-district fallback and imputed delivery charge.
- Persistent experimental notice stayed visible before and after submission, with the exact text **EXPERIMENTAL MODEL — NOT VALIDATED FOR PRODUCTION**, the historical Bangladesh-label explanation, the non-calibrated-score statement and the experimentation-only warning.
- The result was labelled **Experimental historical RTO risk score** and included the model version, `target: historical_is_rto`, limitations and **Not a calibrated probability**. No confidence, accuracy, percentage, flagged-for-review label or production threshold was shown.
- Production status remained separately **Disabled**, with model information unavailable because production RTO prediction is disabled.

### Loading, error and default-disabled states

| Check | Observed behaviour |
|---|---|
| Loading | During a delayed real request, button showed `Submitting…`, loading overlay was present, and no result or score was shown. Result appeared only after the real 200 response. |
| Network error | One browser request was aborted to simulate a network failure. UI showed `Network error. Cannot reach the backend API at /api. Make sure the backend is running.`; no result and no score appeared. |
| Recovery | After removing the abort, the same form submitted again to the real endpoint, returned `0.477708` and displayed `0.478`; the error notice cleared. |
| Experimental mode off (default backend) | Backend restarted without `RTO_EXPERIMENTAL_ENABLED`: experimental health returned `enabled: false`, experimental prediction returned `503 RTO_EXPERIMENTAL_DISABLED`. UI showed no experimental notice, production status `Disabled`, line `Experimental RTO mode: disabled.`, and submitting posted to `/api/predict/rto` (production path). UI showed `Disabled.` with a request reference and no score. |

No fake result appeared in any failure state.

---

## 9. Isolation and safety verification

| Check | Result |
|---|---|
| `RTO_EXPERIMENTAL_ENABLED` default | `false` (`RtoExperimentalSettings().enabled is False`) |
| `RTO_ENABLED` production default | `false` |
| Default disabled app: `GET /rto/experimental/health` | `200`, `status: disabled`, `enabled: false`, `model_loaded: false` |
| Default disabled app: `POST /predict/rto/experimental` | `503 RTO_EXPERIMENTAL_DISABLED`, no score |
| Default disabled app: `POST /predict/rto` | `503 RTO_DISABLED` |
| Default disabled app: `GET /rto/health` | `200`, `status: disabled`, `model_loaded: false` |
| Default disabled app: `GET /rto/model-info` | `503 RTO_DISABLED` |
| Experimental enabled app: `/rto/experimental/health` | `200`, `status: ok`, `model_status: exploratory`, hash shown |
| Experimental enabled app: `/predict/rto/experimental` | `200` with genuine score |
| Experimental enabled app: production `/rto/health` | `disabled`, `model_loaded: false` |
| Experimental enabled app: production `POST /predict/rto` | `503 RTO_DISABLED` |
| Experimental enabled app: production `GET /rto/model-info` | `503 RTO_DISABLED` |
| Production service state with experimental enabled | `disabled`; no production model loaded; registry versions `[]` |
| Experimental classifier loaded | `LogisticRegression` |
| Artifact SHA-256 mismatch | rejected with `artifact_integrity_failed` |
| Missing artifact | rejected with `artifact_missing` and `503 RTO_EXPERIMENTAL_MODEL_UNAVAILABLE` when enabled |
| Product-return `/health` | `200`, `model_loaded: true`, `model_file: best_model.joblib` |
| Product-return `/model-info` | `200`, target `returned`, model type `RandomForestClassifier` |
| Product-return `/predict` | `200`, `predicted_label: returned`, `return_risk_score` present, no `risk_score` key |
| No product-return fallback for RTO | Covered by `backend/tests/test_rto_experimental.py` and `backend/tests/test_rto_api.py`: experimental path succeeds without calling product-return or production RTO services; production path never calls the product-return service |
| No production registry loading of experimental model | Production model directory remains separate (`backend/rto_models`), production state disabled and model is `None` |

---

## 10. Known limitations and unresolved defects

### Defects found

**No correctness defect was found in the audited scope.** No code correction was made and no regression test was added for a defect, because there was no defect to correct. The audit script and this report are the only additions in this phase.

### Known limitations and unresolved risks

1. **Historical target and weak exploratory model.** The score predicts the historical `isRTO` label from the June 2019 Bangladesh dataset. It is not a completed-RTO model, not calibrated, not trained on Indian merchant data, and the Phase 3 baseline is weak. It must not be used for production order decisions.
2. **Extreme finite amounts saturate the score.** The canonical schema requires finite, non-negative amounts with at most 2 decimals, but sets no maximum. Extreme values such as `order_value=1e12`/`1e308` return `0.0`, and `delivery_charge=1e100`/`1e308` return `1.0`. These outputs are finite, in `[0, 1]`, and match the saved pipeline's direct output, but they are outside the training range and not meaningful business inputs. No arbitrary upper limit was added because the canonical contract defines no maximum; an input-range policy would be a product/contract decision.
3. **Rounding differences are intentional.** The API returns 6-decimal scores and the UI displays 3 decimals. Direct versus API comparison therefore shows differences up to about `5e-7`; displayed values can differ from the raw API score by display rounding only.
4. **Unseen categories depend on the fallback bucket.** Unseen or rare districts and non-canonical sources map to the model's `Other` level with a warning. Different unseen districts therefore receive the same score. In the Phase 3 validation rows, 443 of 2,716 rows triggered this fallback; their API scores still matched the original validation predictions.
5. **Missing delivery charge uses stored imputation.** Missing `delivery_charge` is imputed by the saved pipeline with the training median `55.0` and sets `delivery_charge_missing=1`. In the Phase 3 data that indicator was constant zero and its fitted coefficient was zero; the score change for missing charge comes from the median imputation, not an independently fitted missingness effect.
6. **Artifact serialization compatibility.** The saved artifact still stores `__main__.RareCategoryGrouper`. The experimental loader handles this with an identical class shim and restores `__main__`. A future retrained artifact should move the class into an importable module and be registered under the normal production registry.
7. **Experimental choice depends on health.** The frontend selects the experimental endpoint only when `/rto/experimental/health` reports `enabled: true`; otherwise it keeps the production disabled path. If that health request fails while another API route is reachable, the form will not choose experimental mode. It still never shows a fake score.
8. **No new performance claims.** This audit verifies plumbing, repeatability, validation and displayed outputs. It does not establish predictive quality, calibration, fairness or business value of the Phase 3 model.

---

## Verification command results (executed)

| Check | Result |
|---|---|
| `python3 backend/ml/audit_experimental_serving.py` | exit 0 |
| `python3 -m pytest backend/tests -q` | 183 passed, 1 existing Starlette/httpx deprecation warning, exit 0 |
| `cd frontend && npm test` | 99 passed, 6 live tests skipped, exit 0 |
| `cd frontend && LIVE_API_URL=http://127.0.0.1:8000 npm test` | 105 passed across 9 files, exit 0 |
| `cd frontend && npm run typecheck` | exit 0 |
| `cd frontend && npm run lint` | exit 0 |
| `cd frontend && NEXT_PUBLIC_API_BASE_URL=/api NEXT_TELEMETRY_DISABLED=1 npm run build` | exit 0 |
| Live browser verification | 3 real orders, loading state, network failure and recovery, default-disabled state all checked as described in Section 8 |
