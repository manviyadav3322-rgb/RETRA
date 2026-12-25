# RETRA — Canonical Feature Specification

**Status:** Phase 6 design authority. **Not implemented.**
**Scope:** COD RTO risk at **order placement**. Defines the one canonical feature/field specification for the external API contract, the prepared data and future model versions. Where earlier Phase 2–5 drafts differ, this document (together with `API_CONTRACT_FINAL.md`) is the canonical resolution; see `ARCHITECTURE_CONSISTENCY_REVIEW.md`.

**Basis:**
- Phase 2 policy: `backend/ml/feature_policy.md` (prepared dataset `backend/ml/outputs/rto_modelling_dataset.csv`).
- Phase 3 actual features: `backend/ml/train_baselines.py`, 9 features, pipelines fitted on 1–10 June 2019.
- Phase 5 draft contract: `backend/ml/DATA_CONTRACT.md`.
- **Not yet deployable:** Phase 3 models are exploratory, target the historical `isRTO` label (not the Phase 5 completed-RTO target), and use a Bangladesh-market, June-2019 dataset.

---

## 1. Canonical vocabulary rules

1. **External (API) canonical values are lower-case strings.** Internal training labels keep their existing values; a model-version mapping layer converts between external canonical values and training values.
2. **Closed enums** (`order_type`, `order_source`, `payment_method`) accept only the canonical values listed for the contract version. Anything else is a **422 validation error** (invalid input), not a silent mapping.
3. **Open categorical** (`district`) is a validated short string. A well-formed value not seen in training is **accepted** and passed through the model's stored fallback mapping (for example `Other`) with a warning. It is not rejected by default.
4. **Derived features** (`zero_order_value`, `delivery_charge_missing`) are computed by the server from request inputs. Clients must never send them; extra/unknown fields are rejected (`extra="forbid"`).
5. **Scope gate** `payment_method` is required on the request but is **not a model feature**. Only `cod` is accepted by the RTO endpoint.
6. **Metadata only** (`order_id`, `customer_key`, `order_placed_at`, `merchant_currency`, `metadata`) is never a model feature. History fields are not in contract v1.
7. All learned transformations (imputation statistics, scaling, rare-category mapping, one-hot encoder) belong to the saved training pipeline or its immutable model metadata. The server never fits from live requests.

---

## 2. Request fields → model features (canonical mapping)

| External request field | Type | Required? | Validation / canonical values | Missing policy | Available at placement? | Transformation → model feature |
|---|---|---|---|---|---|---|
| `order_value` | number | **Required** | Finite, `>= 0`, at most 2 decimals; boolean not accepted | Missing → 422 | Yes | Feature `order_value` (numeric, unchanged). Currency is merchant-configured; do not mix currencies. |
| `delivery_charge` | number or null | Optional | Finite, `>= 0`, at most 2 decimals | Absent/null allowed → pipeline training-fit median imputation + warning `delivery_charge_imputed`; server derives `delivery_charge_missing = 1` | Yes | Feature `delivery_charge` (numeric; imputed/scaled inside pipeline). |
| `order_type` | enum | **Required** | `normal`, `express`, `unknown` | Missing/null → 422; use `unknown` when the merchant does not know | Yes | Feature `order_type`. External `unknown` maps to training level `Unknown`; `normal`/`express` map as-is. |
| `order_source` | enum | **Required** | `android`, `mobile-site`, `desktop`, `other`, `unknown` | Missing/null → 422; use `unknown` when unknown | Yes | Feature `order_source`. `android`, `mobile-site`, `desktop`, `unknown` map as-is (training had these lower-case). External `other` goes through the training rare-category fallback → `Other`. |
| `district` | string | **Required** | Trimmed; 1–64 chars; canonical district name/code; literal `unknown` allowed for a genuinely missing district; no full street address or personal data | Missing/null/empty → 422; send `unknown` if district unavailable | Yes | Feature `district`. If the value matches a training level, use it; otherwise the stored rare-category mapping sends it to `Other` and the response warns `unseen_category_fallback`. |
| `is_cart_order` | boolean | **Required** | Strict JSON `true`/`false` (no `0`/`1` strings) | Missing/null → 422 | Yes | Feature `is_cart_order`, mapped `true → 1`, `false → 0`. |
| `order_from_promotional_event` | boolean | **Required** | Strict JSON `true`/`false` | Missing/null → 422 | Yes | Feature `order_from_promotional_event`, mapped `true → 1`, `false → 0`. |
| `payment_method` | enum | **Required** | `cod` only | Missing or any other value → 422 (non-COD is out of scope) | Yes | **Not a feature.** Scope gate only. |
| `cod_amount` | number or null | Optional | Finite, `>= 0`, `<= order_value`, at most 2 decimals | Allowed | Yes | **Not used by any current model**; echoed in `ignored_fields` (contract field for future models). |
| `order_id` | string or null | Optional | 1–128 chars; pseudonymous merchant reference; no spaces/PII recommended | Allowed | Yes | **Never a feature.** Echoed in response; used only for logging/idempotency reference. |
| `customer_key` | string or null | Optional | 1–128 chars; merchant-scoped pseudonymous surrogate; no raw phone/email/name | Allowed | Yes | **Never a feature.** v1 ignores it; not logged raw. Reserved for future history contract version. |
| `product_category` | string or null | Optional | 1–64 chars, trimmed, canonical label | Allowed | Yes | **Not used by current model**; listed in `ignored_fields` for v1 (future model feature only after retraining). |
| `item_count` | integer or null | Optional | `1–1000`, whole number, boolean rejected | Allowed | Yes | **Not used by current model**; `ignored_fields`. |
| `order_placed_at` | timestamp or null | Optional | ISO 8601 with UTC offset/`Z`; not more than 5 minutes in the future | Allowed | Yes | **Never a feature.** Metadata only. |
| `merchant_currency` | string or null | Optional | ISO 4217; must equal configured currency, else 422 | Allowed | n/a | **Never a feature.** Config guard. |
| `metadata` | object or null | Optional | ≤ 10 keys; short scalar values; no PII | Allowed | Yes | **Never a feature.** Not used for scoring; do not echo arbitrary metadata. |
| `history` | object or null | **Not in contract v1** | Reserved for future version | n/a | At placement via history lookup only | Future history features only (`CUSTOMER_HISTORY_DESIGN.md`); none exist in any current model. |

### 2.1 Server-derived features (never accepted from client)

| Derived feature | Rule | Missing flag | Notes |
|---|---|---|---|
| `zero_order_value` | `1` if `order_value == 0`, else `0` | Never missing | Exactly matches Phase 2/3 (`zero_order_value = (order_value == 0)`). |
| `delivery_charge_missing` | `1` if `delivery_charge` is null/absent, else `0` | Never missing | The only missing `DeliveryCharge` in historical COD data is in the review-only period (21 June), so this indicator is constant 0 in the Phase 3 train/validation data. Any model relying on it must be validated with missing inputs before serving. |

Any request containing `zero_order_value`, `delivery_charge_missing`, `is_rto`, `risk_score`, `threshold_used`, history aggregates or other unknown keys is rejected by the schema (`extra="forbid"`, 422).

---

## 3. Canonical model feature specification (Phase 3 feature set)

All Phase 3 models (Logistic Regression, Random Forest, Gradient Boosting) share the same preprocessing pipeline. The future API must compute the same features in the same order and types.

| # | Model feature | Type in training | Source | Missing in training data | Expected API derivation | Preprocessing in Phase 3 pipeline |
|---:|---|---|---|---|---|---|
| 1 | `order_value` | numeric (integer BDT historically) | Direct request `order_value` | 0 | Direct | `SimpleImputer(median)` → `StandardScaler` |
| 2 | `zero_order_value` | binary `0/1` | Derived from `order_value` | 0 | `1` iff `order_value == 0` | Passthrough |
| 3 | `delivery_charge` | numeric (float BDT) | Request `delivery_charge` (nullable) | 1 row overall; **0 in train/validation** | Direct, null allowed | `SimpleImputer(median)` → `StandardScaler` (training median was `55.0`) |
| 4 | `delivery_charge_missing` | binary `0/1` | Derived from `delivery_charge` | 0 | `1` iff `delivery_charge` is absent/null | Passthrough |
| 5 | `order_type` | categorical: `normal`, `express`, `Unknown` | Request `order_type` | 316 → `Unknown` | Map external `unknown` → `Unknown` | `RareCategoryGrouper(min_count=20)` → `OneHotEncoder(handle_unknown="ignore")` |
| 6 | `order_source` | categorical: `android`, `mobile-site`, `desktop`, `unknown`, plus rare raw levels (`others`, `byphone`, `ajkerdeal`, `www.google.com`) | Request `order_source` | 138 → `unknown` | Direct for 4 known values; `other` → fallback `Other` | Same rare grouper → one-hot. Only `android`, `mobile-site`, `desktop`, `unknown` (≥20 train rows) plus buckets were kept as own levels; all rare/unknown raw values → `Other`. |
| 7 | `district` | categorical (69 names, first-letter capitalised) | Request `district` | 0 | Trimmed canonical district; unseen/rare → `Other` | Same rare grouper (38 named districts kept + buckets) → one-hot. |
| 8 | `is_cart_order` | binary `0/1` | Request `is_cart_order` boolean | 0 | `1` for `true`, `0` for `false` | Passthrough |
| 9 | `order_from_promotional_event` | binary `0/1` | Request `order_from_promotional_event` boolean | 0 | `1` for `true`, `0` for `false` | Passthrough |

**Feature policy exclusions (never features in any version without a new leakage review):** `order_id`, `customer_key`/raw `user_id`, `placed_at`/`order_placed_at`, confirmation timestamp and derived delay, `payment_method` (constant within COD), courier service (100% missing historically), outcome fields (`is_rto`, `label_status`, any delivery/RTO/cancel timestamp) and `late_period_unverified`/split metadata.

**Historical currency caveat:** the exploratory data and models use BDT amounts from Bangladesh (June 2019). A future Indian deployment needs a model trained on INR data from the target market. The API contract is currency-neutral; the model version metadata must record the training currency, and the service must verify `merchant_currency` matches the configured deployment currency.

---

## 4. Categorical vocabulary: external canonical vs historical training levels

| Feature | External canonical values (contract v1) | Historical training levels (Phase 3) | Mapping / fallback rule | Future additions |
|---|---|---|---|---|
| `order_type` | `normal`, `express`, `unknown` | `normal`, `express`, `Unknown` | External `unknown` → training `Unknown`; other two unchanged. | `same_day` was in the Phase 5 draft but not in training data; not accepted in v1. Add only when a trained model version declares it. Merchant adapter must map its `standard`/`normal` label to `normal`. |
| `order_source` | `android`, `mobile-site`, `desktop`, `other`, `unknown` | `android`, `mobile-site`, `desktop`, `unknown`, plus rare raw labels mapped to `Other` | Known 4 pass unchanged; external `other`/any canonical value unknown to the model version goes through the stored fallback to `Other` with warning. | Phase 5 draft names `mobile_web`, `ios`, `marketplace`, `social` are **not** in v1. Adapter maps `mobile_web` → `mobile-site`; other new channels map to `other` (or `unknown`) until a retrained version supports them. |
| `district` | Open string: canonical district name/code, or literal `unknown` | 69 values, first-letter capitalised (`Khulna City`, etc.); 38 kept as own levels, rest → `Other` | Exact canonical match preferred. Valid unseen district accepted → model fallback `Other` + warning `unseen_category_fallback`. Adapter should use the district list exposed by `/rto/model-info`. | No fixed enum; new districts are handled through fallback and future retraining. |
| `payment_method` | `cod` | Not a feature; data filtered to `MPD`/`MPC` | Gate only. | Other COD subtypes only via a new contract/model version. |

**Adapter rule (merchant side):** raw merchant labels must be mapped to the external canonical values before calling RETRA. The API rejects raw labels outside the canonical enum with 422 and the list of allowed values. The server never guesses "closest" categories.

---

## 5. Unknown, missing and invalid category behaviour (canonical)

| Situation | Classification | API behaviour | Model behaviour |
|---|---|---|---|
| Missing required categorical (`order_type`, `order_source`, `district`, `payment_method`) or null | Invalid request | **422** `VALIDATION_ERROR`, field-level error | No score |
| Empty/whitespace string, wrong JSON type (for example number for district, string for boolean), value over 64 chars, boolean sent as number | Invalid request | **422** | No score |
| Closed-enum value not in contract list (for example `order_source = "ios"` in v1, `order_type = "standard"`, typo `"andrroid"`) | Invalid input | **422**, message lists allowed canonical values | No score |
| Valid closed-enum value declared by contract but not seen by this model version | Unfamiliar category (valid) | **200**, mapped via model version's fallback mapping; warning `unseen_category_fallback` listing the field |
| New / unseen district (well-formed, non-empty, ≤ 64 chars) | Unfamiliar category (valid) | **200**, mapped through the stored rare-category fallback (`Other`); warning `unseen_category_fallback` |
| Merchant-specific raw category label sent inside a closed enum | Invalid at RETRA boundary | **422**; merchant adapter must map it to a canonical value (or send `other`/`unknown`) | No score |
| Categorical unavailable in merchant system | Merchant sends explicit `unknown` (or `other` where semantically correct) | **200**; treated as the explicit unknown/other bucket | No missing-field imputation needed |
| Valid unfamiliar value but the model version has no fallback bucket for that feature | Unsupported input for that version | **422** `UNSUPPORTED_CATEGORY` (or 503 if metadata misconfigured) | No score |

Key distinction:
- **Invalid** = malformed, missing required, wrong type, empty, or outside the declared contract values → reject with 422.
- **Unfamiliar but valid** = allowed by contract syntax/canonical vocabulary but not present in the trained model's known levels → accept, use the stored training-time fallback, warn the caller. Do not reject all unseen values by default when the pipeline has a safe fallback.

`/rto/model-info` must publish, per model version: allowed contract values, known training levels, whether a fallback exists and its label, and the canonical district list/format. This lets merchant adapters map correctly.

---

## 6. Missing-value policy summary

| Field type | Missing allowed? | Handling |
|---|---|---|
| Required (`order_value`, `order_type`, `order_source`, `district`, `is_cart_order`, `order_from_promotional_event`, `payment_method`) | **No** | 422. Use explicit `unknown`/`other` inside the allowed vocabulary only where documented. |
| Optional numeric `delivery_charge` | Yes | Null/absent → indicator `delivery_charge_missing = 1`, pipeline training-fit imputation (stored median), warning `delivery_charge_imputed`. |
| Optional future metadata (`cod_amount`, `order_id`, `customer_key`, `product_category`, `item_count`, `order_placed_at`, `merchant_currency`, `metadata`) | Yes | Null/absent accepted; not used by v1 model; listed in `ignored_fields` if sent for fields not in the model version. |
| Derived features (`zero_order_value`, `delivery_charge_missing`) | Not applicable | Always computed by server; never client-supplied. |
| History block (future) | n/a in v1 | Not accepted in v1 (extra field → 422); future contract version only. |

---

## 7. Encoding and versioning rules for future model versions

1. Every saved model version stores its own preprocessing pipeline (imputation, scaling, rare-category mapping, one-hot) and a metadata mapping from canonical request fields/values to training features. The Phase 3 saved pickles currently rely on `__main__.RareCategoryGrouper`; before any serving/training run, move that class to an importable module so the pipeline loads portably.
2. A model version's `feature_list` is authoritative. `/rto/model-info` exposes the exact feature list, types, canonical input fields, allowed values, fallback mappings and any derived-feature rules.
3. Adding a new request field as a **model feature**, changing an enum meaning, adding a new category label (for example `same_day`), changing a currency/market, or adding history features requires a new model version and (if the API shape or enums change) a new contract version (`rto-contract-v2`).
4. Rare-category threshold and category mappings are learned on the training rows only and stored in the model artefact. No live request may alter them.
5. No target encoding, no future-order/customer history, no identifiers or timestamps as features, and no outcome fields may be added without a new leakage review.

---

## 8. Open decisions affecting this spec

| Decision | Owner | Current default in this spec |
|---|---|---|
| Canonical currency/market and district naming (Indian states/districts/pincodes) | Merchant / product owner | Contract is currency-neutral; model must be trained on the target market; `merchant_currency` must match config. |
| How merchant maps its order source/type labels (`standard`→`normal`, `mobile_web`→`mobile-site`, etc.) | Merchant data owner | Adapter maps to canonical; API rejects non-canonical values. |
| Whether `delivery_charge` is always available at placement | Merchant | Treated as optional with imputation + warning; verify model handles missing before serving. |
| Whether `order_type = same_day` must be supported in release 1 | Merchant + ML owner | Not supported in v1; requires retrained model version. |
| Whether `product_category`/`item_count`/`cod_amount` are supplied now (stored/ignored) or omitted | Merchant | Allowed optional; ignored by v1 model and listed in `ignored_fields`. |
| Whether customer history is wanted and a stable pseudonymous key supplied | Merchant + legal | No history in v1; `customer_key` ignored and not logged raw. |
