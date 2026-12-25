# RETRA — Architecture Consistency & Readiness Review

**Phase:** 6 (cross-document technical review). **No application code, model, dataset or existing document was modified in this phase.**
**Documents inspected:** `backend/audit/RTO_PHASE1_AUDIT.md`, `backend/audit/rto_data_audit.py`, `backend/audit/outputs/audit_summary.json`, `backend/ml/feature_policy.md`, `LEAKAGE_AUDIT.md`, `EVALUATION_PLAN.md`, `prepare_rto_data.py`, `MODEL_EXPERIMENT_REPORT.md`, `MODEL_DIAGNOSTICS.md`, `train_baselines.py`, `diagnose_baselines.py`, Phase 5 documents (`DATA_CONTRACT.md`, `TARGET_DEFINITION.md`, `CUSTOMER_HISTORY_DESIGN.md`, `PRODUCTION_ARCHITECTURE.md`, `DATA_ACQUISITION_PLAN.md`), `backend/data/`/`files/RTOdata.csv`, notebook, and existing FastAPI backend (`app/main.py`, `app/schemas.py`, `app/model_service.py`, `app/config.py`) + frontend (`src/lib/api.ts`, `src/lib/types.ts`, routes).
**Phase 6 canonical outputs:** `CANONICAL_FEATURE_SPEC.md`, `API_CONTRACT_FINAL.md`, `IMPLEMENTATION_READINESS.md` (this review resolves contradictions in those documents; existing Phase 5 documents are left unchanged and listed under “Proposed document changes”).

---

## 1. Historical target compatibility

### What the original dataset actually says

| Source | Exact wording / evidence |
|---|---|
| Notebook cell 1 (problem description) | “Many customers cancel their order when the product is already on shipping. Then customer don't response and the product is return back to office.” Task: “predict who will Cancel the product order after product is already on shipping.” |
| Notebook cell 5 (column descriptions) | “isRTO ( Order canceled after product is already on shipping )” |
| `RTOdata.csv` columns | 14 columns: identifiers, order attributes, `OrderPlacedDay`, `OrderConfirmDayOverPhone`, `courierService` (all missing), `isRTO` (`Yes`/`No`). **No** status history, dispatch timestamp, delivery timestamp, RTO-initiated timestamp, RTO-completed timestamp, cancellation-stage flag, or export timestamp. |
| Phase 1 audit | `isRTO` distribution No 8,465 / Yes 1,535; COD subset No 7,068 / Yes 1,510; prevalence falls from 28.6% (1–10 June) to 3.3% (21–26 June); confirmation timestamp unreliable and post-placement; no way to distinguish “delivered” from “outcome not yet known”. |
| Notebook preprocessing | Drops timestamps, randomly splits, uses label/binary encoding, drops `OrderId`, keeps `UserId`, imputes missing values randomly; also loads a second file `RTO_data_new.csv` not present here. No label maturity or terminal-state definition. |

### What `isRTO` can and cannot mean

The historical label is a **single binary flag whose documented meaning is “order cancelled after the product is already on shipping”**. It does **not** record a terminal shipment outcome. A `Yes` is consistent with several possibilities that the data cannot separate:
- an RTO process initiated (parcel on its way back) — maybe not completed;
- a completed return to origin/seller/warehouse;
- a customer cancellation after dispatch where the parcel may still have been delivered or lost;
- another post-shipping cancellation/return event.

A `No` is even less certain: it may be a successful delivery, or an order still in transit at export time (right-censoring), and there is no timestamp to tell.

### Answer: can the existing experimental models be described as predicting completed RTO?

**No.** The Phase 3 models were trained and evaluated on the historical `isRTO` column as defined above (COD `MPD`/`MPC` subset, 1–10 June train / 11–15 June validation, 21–26 June excluded). They must be described precisely as:

> **Exploratory models of the historical `isRTO = Yes` label** from a June 2019 Bangladesh-market dataset. The source defines that label as “order cancelled after the product is already on shipping”. It does **not** establish that the RTO process completed, that a delivery was confirmed for negatives, or that outcomes were mature at export. The models are not validated for the Phase 5 target “RTO completed vs confirmed delivery”.

**What is missing to align with the Phase 5 target:**
1. Explicit terminal order/shipment status (RTO completed vs delivered vs initiated/in-progress vs pre-dispatch cancelled vs lost/disputed).
2. Delivery completion timestamp and RTO completion timestamp.
3. Dispatch timestamp and pre-dispatch cancellation timestamp.
4. Data extraction timestamp (`extracted_at`) and observation window.
5. Evidence of outcome maturity (follow-up length, repeated snapshots/flip rate).
6. Verified provenance and market suitability (the dataset is Bangladesh, June 2019 — not Indian, single month).
7. Explicit mapping of raw statuses to canonical states.

**Rule:** do not silently relabel historical `isRTO` as completed RTO, and do not retrain on it and call the result a completed-RTO model. The historical models stay labelled exploratory; the new target applies only to future merchant data with the required fields. Any UI or report display of the historical experiments must keep the historical-label description.

---

## 2. Feature-contract consistency

### 2.1 Three views compared

| Area | Phase 2 feature policy | Phase 3 actual training | Phase 5 draft contract | Resolution (canonical) |
|---|---|---|---|---|
| `order_value` | Included numeric, integer BDT, ≥0, zeros kept; 360 zero rows retained | Feature `order_value` unchanged; `StandardScaler` (all models) | Required number ≥0, ≤2 decimals, currency-neutral | Canonical feature `order_value` numeric ≥0; zero allowed; derived `zero_order_value`; currency must match training market; historical BDT model not deployable to INR. |
| `zero_order_value` | Derived binary indicator from `OrderValue == 0`; included | Feature; 1 iff zero; passthrough | Not listed in request (good) but derived rule not in contract table | Server-derived only from `order_value`; never accepted from client; reject if sent. |
| `delivery_charge` | Numeric included; 1 missing row kept empty + indicator; impute in-fold | Feature; median imputation + scaler; missing row was in 21 June (so 0 missing in train/val) | Optional number or null | Optional nullable; null → training-median imputation + indicator `delivery_charge_missing=1` + warning `delivery_charge_imputed`; validate missing path before serving any model that uses it. |
| `delivery_charge_missing` | Binary indicator; include | Feature; constant 0 in train/validation | Not explicitly in request (derived) | Server-derived; never accepted; currently zero-variance in exploratory data (no evidence of benefit). |
| `order_type` | Include; missing → `"Unknown"`; phase 1 values normal/express | Categorical levels `normal`, `express`, `Unknown`; rare grouper + one-hot | Required enum `standard`, `express`, `same_day`, `unknown` (mismatch) | Canonical v1 enum: `normal`, `express`, `unknown`; `unknown` maps to training `Unknown`; `standard` and `same_day` not accepted in v1; adapter maps `standard → normal`; `same_day` needs future retrained model version. |
| `order_source` | Include; missing/invalid `-1` → `unknown`; rare recorded values kept; grouping fitted on train | Raw levels `android`, `mobile-site`, `desktop`, `unknown`, `others`, `byphone`, `ajkerdeal`, `www.google.com`; rare grouper kept 4 named levels + `unknown` buckets, others → `Other` | Required enum `android`, `ios`, `mobile_web`, `desktop`, `marketplace`, `social`, `other`, `unknown` (mismatch) | Canonical v1 enum: `android`, `mobile-site`, `desktop`, `other`, `unknown`; `mobile_web`→`mobile-site`; `other` maps to fallback `Other`; `ios`/`marketplace`/`social` not accepted in v1 (adapter maps to `other`/`unknown` until retrained model supports them); no case-insensitive guessing. |
| `district` | Include; text trimmed, first letter capitalised; 69 levels; rare grouping train-only | 69 level values; 38 kept + `Other` bucket via grouper min 20 | Required string 1–64 chars, trimmed, canonical region name/code per merchant | Open categorical: required trimmed string 1–64 chars or literal `unknown`; valid unseen district accepted and mapped to stored fallback `Other` with warning; empty/missing/malformed → 422; no PII/full addresses. |
| `is_cart_order` | Include; Yes→1, No→0 | Binary 0/1; passthrough | Required boolean | Required strict boolean; server maps true→1/false→0; missing/null → 422. |
| `order_from_promotional_event` | Include; Yes→1, No→0 | Binary 0/1; passthrough | Required boolean | Required strict boolean; server maps true→1/false→0; missing/null → 422. |
| `payment_method` | Exclude as feature; constant within COD | Not a training feature; data filtered to MPD/MPC | Required enum `cod` only (scope gate) | Required `cod`; **not a model feature**; other values 422. Consistent as gate only. |
| `order_id` / `customer_key` (UserId) | Identifiers excluded from features; metadata only | Not in features | Optional identifiers; never features | Never features; metadata/logging only; reject derived/client override fields. |
| `order_placed_at` / `OrderPlacedDay` | Used only for chronological split, not feature | Used for split only | Optional metadata timestamp | Never a feature; ISO 8601 with offset; future-time guard; used for logging/latency only in v1. |
| `OrderConfirmDayOverPhone` | Excluded completely | Not present | Not accepted | Never accepted; post-placement and unreliable. |
| `courierService` | 100% missing → excluded | Not present | Not accepted | Never accepted; no fabrication. |
| `isRTO` | Target, never input | Target; train/validation target `is_rto` | Response/request never accepts target; target defined as completed RTO | API rejects `is_rto`; historical column kept as exploratory label only (see Section 1). |
| `cod_amount`, `product_category`, `item_count`, `history` | Not in Phase 2/3 baseline | Not features | Optional fields (history explicitly future) | Allowed optional for future; not used by v1; echoed in `ignored_fields`; derive/no feature until a model version declares them. `history` is not accepted in v1 (422 extra field). |
| Currency/market | BDT (Bangladesh) in historical data | BDT, not exposed | Currency-neutral contract with optional `merchant_currency` | Contract neutral; model metadata records training currency/market; Indian deployment needs an INR/India-trained model. |

**Feature-contract consistency verdict:** The **underlying nine-feature set is consistent** across Phase 2 and Phase 3, and the Phase 5 optional/derived split is compatible once the vocabulary mapping is fixed. The **Phase 5 categorical enums and casing do not match the trained vocabularies** (`standard`/`same_day` vs `normal`; `mobile_web`/`ios`/`marketplace`/`social` vs `mobile-site` and training levels; `unknown` vs `Unknown`). `delivery_charge` optionality and `payment_method` scope-gate were under-specified in Phase 5. These are resolved in `CANONICAL_FEATURE_SPEC.md`.

### 2.2 Encoding/transformation checks

- Phase 3 uses one shared preprocessing pipeline for all three models: numeric (`order_value`, `delivery_charge`) median imputation + `StandardScaler`; binaries passthrough; categoricals `RareCategoryGrouper(min_count=20)` (fitted on train only; rare/unseen → `Other`, `Unknown`/`unknown` kept) then `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- Consequence for API: for any unseen/rare categorical value, the grouper must map it to `Other`; the one-hot encoder alone would silently zero an unseen level. The API mapping layer must ensure canonical→training mapping feeds the pipeline correctly.
- Consequence for explanations: one-hot full dummy levels + intercept + L2 in LR means categorical coefficients are relative to the regularised mean, not a clean baseline; explanation output must be null unless validated, not guessed.
- No target, ID, date, confirmation or post-placement fields exist in the training features (verified in Phase 4). All features are placement-time available.

---

## 3. Unknown category behaviour (summary; full table in `CANONICAL_FEATURE_SPEC.md` §5)

The draft had an internal tension: “strict enum, unknown → 422” versus “do not reject all unseen categories when the pipeline can safely handle them”. Resolution:
- **Invalid input** (malformed type, empty/whitespace, missing required, outside declared canonical enum, over-length, PII-style/unsafe, extra fields) → **422**. No score.
- **Valid but unfamiliar category** (well-formed canonical district never seen in training; valid canonical enum value that the model version does not know but has a stored fallback for) → **accept, apply the stored training-time fallback, return `unseen_category_fallback` warning**, still 200. Not rejected by default.
- **Merchant-specific raw labels inside a closed enum** → invalid at the API boundary (422 with allowed canonical values); the merchant adapter maps its own labels to canonical values (e.g. `standard → normal`, `mobile_web → mobile-site`) or sends `other`/`unknown`.
- **Model version with no fallback for a valid canonical value** → 422 `UNSUPPORTED_CATEGORY` (misconfiguration guard; should be prevented by metadata validation).
- `district` is an open vocabulary: any well-formed 1–64 char string is syntactically valid and allowed; unseen values go through the fallback with a warning. `/rto/model-info` publishes known levels and canonical district list/format.
- `order_type`, `order_source`, `payment_method` are closed canonical enums for v1, aligned to the historical vocabulary plus `other` for source. Future labels require a new model/contract version.

---

## 4. API contract consistency

Reviewed Phase 5 `DATA_CONTRACT.md` + `PRODUCTION_ARCHITECTURE.md` against existing FastAPI app and the frontend client.

| Check | Finding | Resolution |
|---|---|---|
| Existing routes untouched | Existing `main.py` defines only `/health`, `/model-info`, `/predict`; all three stay as-is. | Keep existing endpoints and frontend calls (`/health`, `/model-info`, `/predict`, history) unchanged. |
| Route conflict | New `POST /predict/rto` is distinct from existing `POST /predict`; no route currently uses `/rto/*`. | Use `/predict/rto`, `/rto/model-info`, `/rto/health` as one isolated RTO router. |
| Schema reuse risk | Phase 5 says separate RTO subsystem; existing schemas are strict product-return (`extra="forbid"`, 13 fields, `returned` labels). | Separate RTO request/response models; never reuse `PredictionRequest/Response`; RTO requests reject product-return fields (422). |
| Model isolation | Existing `ModelService` loads `backend/models/best_model.joblib` using `settings.model_path`; no target/name check exists in it for RTO. | Separate `RtoModelService`, separate artefact dir `backend/rto_models/<version>/`, required metadata checks (`model_name`, `target=cod_rto`, contract version, feature list, hash, status); reject `returned`/product-return model; no fallback. |
| Load failure behaviour | Existing `/health` stays `ok/degraded` for product-return; Phase 5 proposed `/rto/health`. | `/rto/health` always 200 with `disabled`/`degraded`/`ok`; `/predict/rto` returns 503 for disabled/unavailable; existing `/health` unchanged. |
| Error format | Phase 5 `DATA_CONTRACT` says 422 `detail` list; `PRODUCTION_ARCHITECTURE` mentions `request_id` and error codes but no exact envelope. | Final unified envelope: `{detail, error_code, request_id}`; 422 detail stays a list of `{loc,msg,type}`; codes table in `API_CONTRACT_FINAL.md` §5. |
| Request field mismatch | Phase 5 enums (`standard`, `same_day`, `mobile_web`, `ios`, `marketplace`, `social`) do not match training; missing-category handling under-specified; `delivery_charge` optional without exact warning. | Adopt `CANONICAL_FEATURE_SPEC.md` enums and rules; final API doc replaces Phase 5 request/response specifics. |
| Threshold control | Existing `/predict` accepts `threshold` query parameter; Phase 5 says threshold belongs to model version, no 0.5 default. | RTO endpoint has **no threshold query parameter** in v1; threshold is fixed per model version/merchant config and returned in response. |
| Response fields | Existing uses `return_risk_score`, `predicted_label: returned`; Phase 5 uses `risk_score`, `flagged_for_review`, etc. | RTO response uses `risk_score`/`flagged_for_review` only; no probability naming; never mix with existing `PredictionResponse`. |
| Serving status | Phase 5 says exploratory not served; no approved model exists. | Default serving disabled (503 `RTO_DISABLED` / `RTO_MODEL_UNAVAILABLE`); exploratory only behind explicit non-production internal flag; never claim approved. |
| Ontology/version fields | Phase 5 response lists `contract_version`, `model_version`, `model_status`, `prediction_timestamp` but target string field not explicit. | Add `target: "cod_rto"` in response and full target definition in `/rto/model-info`. |
| Model-info fields | Phase 5 lists expected metadata; not enumerated as response schema. | Enumerated in `API_CONTRACT_FINAL.md` §3, including category vocabulary and fallback behaviour. |
| Artefact portability | Saved Phase 3 joblib files reference `__main__.RareCategoryGrouper`; loading from another module fails (Phase 4 finding). | Move class to an importable module before any future training/loading; never serve the current pickles directly. |
| Frontend | Frontend only calls existing `/health`, `/model-info`, `/predict`; labels current product-return as experimental and not COD RTO. | No frontend change now. Future RTO UI must be separate from the 13-field form and must not call `/predict`. |

**API implementability:** the proposed API is implementable within the existing FastAPI app as an isolated router plus service, without touching current routes, and with strict schema validation matching the project's Pydantic style. It is **not implemented**. The main non-code prerequisite is availability of an approved model; until then the implementable behaviour is 503/disabled plus health/info.

---

## 5. Privacy and logging review

| Item | Review finding | Requirement / resolution |
|---|---|---|
| Customer key | Phase 5 proposes `customer_key` as HMAC surrogate, merchant-scoped. | Never a model feature. It is still **pseudonymised personal data** in many legal interpretations; hashing does **not** make it anonymous or by itself establish legal compliance. Do not log raw key. No raw phone/email/name ever. |
| Personal data that must not be logged | Names, phone, email, full address, payment credentials, raw IP/device identifiers, free-text merchant metadata, raw customer/order identifiers. | Prohibit in logs, error messages, model artefacts and API responses. `district`/region codes are lower-risk but still handle as business data with restricted access. |
| Data minimisation | Phase 5 logging lists merchant_id, hashed order ref, feature snapshot, score, latency, warnings. Feature snapshot can reconstruct order attributes. | Log only what is needed for operations/drift; default to minimal fields: prediction_id, request_id, timestamp, model/contract version, merchant opaque ID, hashed order reference, risk score bucket/score, flagged, warnings, latency, error code. Store full feature snapshot only if merchant approves and in a restricted store; never PII. |
| Pseudonymisation | `order_id` hashing/HMAC requires key management, merchant scoping, rotation, separation from re-identification data. | Define key owner/custody/rotation; prefer merchant-supplied pseudonymous order reference; hash where raw references would otherwise be stored; do not claim this removes personal-data obligations. |
| Retention | Phase 5 suggests 90–180 days as example; not approved. | Retention period, storage location, deletion/erasure process and backup handling must be approved by merchant (and legal). No default retention is legally approved by this document. |
| Purpose limitation & legal basis | Using prior customer behaviour/history and outcome linking raises consent/notice/legal-basis questions under India's DPDP Act and merchant contracts. | Merchant/legal review required before history features, raw records or production logs. Do not claim compliance with DPDP or any law because identifiers are hashed. |
| Outcome linking | Later mature outcomes need a secure join to past predictions. | Use restricted store/tokenised key, not public logs; access-controlled reconciliation; no re-identification in logs. |
| Training on logs | Prediction logs do not contain ground truth and may contain production personal data. | No training on logged production requests without explicit approval, legal review and mature outcome labels. |
| History store (future) | Prior-order features need retention/erasure across history aggregates. | Merchant approval for history retention/erasure; recomputation/parity controls from `CUSTOMER_HISTORY_DESIGN.md`; not implemented in v1. |

---

## 6. Contradictions and resolutions

| Issue | Documents affected | Recommended resolution | Requires merchant input? |
|---|---|---|---|
| Historical `isRTO` treated as completed RTO in target-level naming/reporting | `TARGET_DEFINITION.md` vs Phase 1–4 reports; notebook | Keep historical label named historical `isRTO`; describe Phase 3 models as exploratory models of the historical post-shipment cancellation label, not completed RTO. No relabel. New target applies only to future merchant data. | No (technical wording); data owner confirmation of original label definition recommended |
| `order_type` values differ (`standard`/`same_day` vs `normal`) | `DATA_CONTRACT.md` vs `feature_policy.md`/training | Canonical v1: `normal`, `express`, `unknown`; adapter maps `standard→normal`; `same_day` unsupported in v1 until retrained version. | Yes (how merchant maps its labels; whether `same_day` exists) |
| `order_source` values differ (`mobile_web`/`ios`/`marketplace`/`social` vs `mobile-site` and training levels) | `DATA_CONTRACT.md` vs `feature_policy.md`/training | Canonical v1: `android`, `mobile-site`, `desktop`, `other`, `unknown`; adapter maps `mobile_web→mobile-site`; other new channels map to `other`/`unknown` until retrained. | Yes (mapping merchant channels) |
| Category casing (`Unknown`/`unknown`, `Other`/`other`) | Phase 2/3 outputs vs `DATA_CONTRACT.md` | External canonical lower-case; model mapping layer converts (`unknown→Unknown` for `order_type`; `other`→fallback `Other` for source). Do not silently lowercase district. | No (technical) |
| Unseen category handling ambiguous (strict enum vs safe fallback) | `DATA_CONTRACT.md` §3.3 vs review objective | Distinguish invalid (422) from valid-unfamiliar (accept + stored fallback + warning `unseen_category_fallback`); district open vocabulary. | No (technical); merchant mapping guidance needed |
| `delivery_charge` optional in contract but required by pipeline; missing indicator untested | `DATA_CONTRACT.md` vs `feature_policy.md`/Phase 3/4 | Optional nullable; in-pipeline training median + indicator + warning `delivery_charge_imputed`; must validate missing path before serving; consider requiring it if merchant always has it. | Yes (always available at placement? required vs optional) |
| `payment_method` appears like a feature in contract but is constant/excluded from model | Phase 2/3 vs `DATA_CONTRACT.md` | Define as required scope gate only, never in feature vector; other values 422. | No (technical) |
| `order_value` is integer BDT in training vs decimal INR contract | Phases 2–3 vs `DATA_CONTRACT.md`/`DATA_ACQUISITION_PLAN.md` | Contract currency-neutral and decimal; model metadata records training currency/market; no deployment of BDT model for INR; retrain on target-market data. | Yes (market/currency confirmation) |
| `cod_amount`, `product_category`, `item_count`, `customer_key` in request but absent from model | `DATA_CONTRACT.md` vs Phase 3 | Allow optional; list unused fields in `ignored_fields`; only become features in a new model/contract version. | Yes (which optional fields merchant supplies) |
| `history` appears in contract while customer-history design defers it entirely | `DATA_CONTRACT.md` §3.2/§6 vs `CUSTOMER_HISTORY_DESIGN.md` | v1 rejects `history` as unknown field; future contract v2 only after leakage tests and approval. | Yes (history scope, stable key, consent/legal) |
| Error response shape incomplete (`detail` only vs error codes/request_id) | `DATA_CONTRACT.md` vs `PRODUCTION_ARCHITECTURE.md` | Adopt unified `{detail, error_code, request_id}` envelope; 422 detail list; codes in `API_CONTRACT_FINAL.md`. | No (technical) |
| Warning name `legacy_missing_imputed` vs semantic name | `DATA_CONTRACT.md` | Use `delivery_charge_imputed`, `unseen_category_fallback`; document codes. | No (technical) |
| Threshold could be overridden by query like existing `/predict` | `main.py` existing vs Phase 5 | No threshold query parameter in RTO v1; threshold fixed per model version; approval for threshold selection. | Yes (operating threshold/cost/capacity after pilot) |
| Serving exploratory models / default availability unclear | `PRODUCTION_ARCHITECTURE.md` vs `DATA_CONTRACT.md` | Default disabled; no approved model exists; `/predict/rto` 503 `RTO_DISABLED`/`RTO_MODEL_UNAVAILABLE`; exploratory only behind explicit non-production flag with notice. | No (technical policy) |
| Saved-model portability (`__main__.RareCategoryGrouper`) | `train_baselines.py`, Phase 4 report | Move helper class to importable module before any future training/serving; do not serve existing pickles. | No (technical) |
| LR full one-hot + intercept coefficients and draft explanation fields could mislead | Phase 4 diagnostics vs `DATA_CONTRACT.md` | Explanations optional; return `null` unless method validated and mapped correctly; label as associations, not causes; no fake percentages. | Merchant preference only |
| `merchant_id`/hashed identifiers presented as privacy-safe without retention/key governance | `PRODUCTION_ARCHITECTURE.md` | Define key custody/rotation, minimal log fields, restricted snapshot storage, no PII. Explicitly state hashing is pseudonymisation, not legal compliance; legal review required. | Yes (merchant + legal) |
| `risk_band` optional field has no defined cut-offs | `DATA_CONTRACT.md` | Must be `null` unless model version defines validated bands; v1 default `null`. | Merchant preference |
| Customer-history features may use prior outcomes not yet known at placement | `CUSTOMER_HISTORY_DESIGN.md` vs simple “prior orders” phrasing | Explicitly require outcome timestamp `< history_cutoff`; pending outcomes excluded from rate denominators; add time-travel tests. Already fixed in design document; keep as mandatory. | No (technical); data availability of outcome timestamps needs data owner |
| Phase 5 enum/field details superseded by final API contract | `DATA_CONTRACT.md`, `PRODUCTION_ARCHITECTURE.md` vs Phase 6 docs | Treat Phase 6 `CANONICAL_FEATURE_SPEC.md` and `API_CONTRACT_FINAL.md` as authoritative for fields/enums/errors; record proposed changes below. | No (technical) |

---

## 7. Decisions by owner

### Technical decisions made in this review (no merchant input needed)
1. External canonical enums/casing and mapping to training levels (`CANONICAL_FEATURE_SPEC.md`).
2. Invalid vs unfamiliar category handling (422 vs accept-with-fallback-warning).
3. Server-derived indicators and rejection of client-supplied derived/outcome fields.
4. Unified error envelope and codes; no threshold query parameter in RTO v1.
5. Isolated router/service/schema/artefact layout and fail-closed loader checks; no fallback to product-return model.
6. Default serving disabled; 503 until approved model; `/rto/health` always 200.
7. Phase 6 canonical docs supersede conflicting Phase 5 specifics.
8. Keep planned docs/proposals for history strictly as future design; not part of v1.

### Requiring data-owner confirmation
1. Original definition of historical `isRTO` (was it completed return, cancellation after dispatch, RTO initiated, or mixed?) and original data extraction date/observation window.
2. Status vocabulary and terminal states in any future data source.
3. Availability/quality of event timestamps (dispatch, delivered, RTO initiated/completed, cancelled, extracted_at) and repeated snapshots.
4. Target-market data availability (India, multiple months, volumes, customer pseudonymous key, history depth).
5. Whether historical data can be corrected/re-labelled with access to original merchant source (unlikely; do not assume).

### Requiring merchant / product / legal approval
1. Canonical mappings of merchant order types, order sources, districts; whether `same_day` support is needed.
2. Whether `delivery_charge`, `cod_amount`, `product_category`, `item_count` are available at placement and whether they should be required.
3. Operating threshold, missed-RTO cost, false-alarm cost, manual review capacity, and who approves a model (`model_status: approved`).
4. Integration/authentication approach, latency/retention/availability; whether predictions are consumed server-to-server.
5. Logging content, retention period, key custody/rotation, data residency, erasure process; DPDP/merchant-legal review (legal, not just merchant).
6. Customer-history scope, stable pseudonymous key, consent/legal basis for using prior outcomes (merchant + legal).
7. Market/currency confirmation for the first deployment and any future UI screen ownership.

---

## 8. Proposed changes to existing documents (recorded; not applied)

No existing documents were edited in Phase 6. Recommended follow-up edits (or treat Phase 6 docs as authoritative):

1. `backend/ml/DATA_CONTRACT.md`:
   - §3.1: replace `order_type` enum with `normal`, `express`, `unknown`; replace `order_source` enum with `android`, `mobile-site`, `desktop`, `other`, `unknown`; add note that `standard`/`same_day`/`mobile_web`/`ios`/`marketplace`/`social` are not v1 values and explain adapter mapping.
   - §3.2: remove `history` from v1 optional fields (future contract version only); mark `product_category`, `item_count`, `cod_amount`, `customer_key`, `metadata` as `ignored_fields` for v1; mark server-derived fields rejected.
   - §3.3/3.4: replace “all unknown categorical values rejected” with the invalid-vs-unfamiliar rule and open `district`; add explicit fallback warning codes.
   - §4: point to final response schema (add `target`, `prediction_id`, `warnings` codes; `risk_band` null unless defined; explanation null until validated); replace `legacy_missing_imputed` with `delivery_charge_imputed`.
   - §5: state that no threshold query parameter exists; serving default disabled; no approved model.
2. `backend/ml/PRODUCTION_ARCHITECTURE.md`:
   - §2.1/§5: reference `API_CONTRACT_FINAL.md` error envelope `{detail, error_code, request_id}` and status codes; add `RTO_DISABLED` vs `RTO_MODEL_UNAVAILABLE`.
   - §4: add explicit target/model-name loader checks (`cod_rto`, feature list must not include product-return 13 features) and `RTO_ALLOW_EXPLORATORY` policy.
   - §6: clarify hashing is pseudonymisation, not legal compliance; key custody/rotation and retention need approval; no full feature snapshot logged without approval.
3. `backend/ml/MODEL_EXPERIMENT_REPORT.md` and `MODEL_DIAGNOSTICS.md`:
   - Add one-line clarification in title/scope that the target is the historical `isRTO` label (“order cancelled after product is already on shipping”), not the Phase 5 “RTO completed vs confirmed delivery” target; keep all existing exploratory metrics unchanged. Do not relabel historical data.
4. `backend/ml/TARGET_DEFINITION.md`, `CUSTOMER_HISTORY_DESIGN.md`, `DATA_ACQUISITION_PLAN.md`: no direct contradiction identified; cross-reference canonical/API docs where useful.
5. `backend/ml/feature_policy.md`: no change needed for Phase 2 historical data; add cross-reference to canonical external field names if desired.

---

## 9. Footer checks performed

- Target-language comparison: notebook wording quoted verbatim; CSV columns and Phase 1 audit numbers checked.
- Feature vocabularies compared against `preparation_summary.json`, prepared CSV, training script and saved pipeline (`rare_grouper.keep_`, medians, encoders reproduced in Phase 4).
- API route check against `backend/app/main.py`; schemas checked against `backend/app/schemas.py`, `model_service.py`, frontend `api.ts`.
- No files outside the four Phase 6 documents were created or changed; no model/data/API/frontend changes were made.
