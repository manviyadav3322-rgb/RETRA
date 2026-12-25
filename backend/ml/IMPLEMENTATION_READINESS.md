# RETRA — Implementation Readiness Assessment (First Implementation Phase)

**Phase:** 6 review outcome. **No application code was implemented in this phase.**
**Question answered:** Is RETRA ready for its first implementation phase?

---

## 1. Verdict

**READY for a limited, non-serving first implementation phase** (backend scaffolding: schemas, strict validation, isolated router with disabled/unavailable behaviour, model-loading/validation skeleton, health/model-info, privacy-safe logging skeleton and tests).

**NOT ready for:**
- serving real RTO predictions to merchants;
- loading or serving the Phase 3 exploratory models;
- deploying a COD RTO model (no approved model exists);
- training a completed-RTO model (no mature dataset with terminal outcome timestamps);
- frontend RTO UI (not in the first implementation phase);
- any production-readiness claim;
- history features or customer-level features.

The first implementation must **not** be treated as launching RETRA. It is contract/scaffolding work that fails closed with 503 until an approved model exists.

---

## 2. Readiness by area

| Area | Readiness | Evidence / what is ready | What is missing |
|---|---|---|---|
| Target definition | **Design ready; not usable on current data** | `TARGET_DEFINITION.md` defines terminal states, timestamps, maturity, unresolved handling | Raw status mapping and mature merchant data; historical `isRTO` cannot be relabelled; export/observation window unknown |
| Canonical feature spec | **Ready** | `CANONICAL_FEATURE_SPEC.md` resolves enums, casing, types, missing policy, derived fields, unknown handling | Merchant mapping of its raw labels/districts; confirm optional fields |
| API contract | **Ready for implementation design** | `API_CONTRACT_FINAL.md`: endpoints, schemas, error envelope, versioning, isolation tests, serving policy | Nothing major technical; auth/gateway and merchant integration later |
| Existing API isolation | **Ready to implement** | Existing routes inspected (`main.py`, `schemas.py`, `model_service.py`); separate router/service/artifact dir defined; Phase 4 confirmed existing routes must remain unchanged | Implementation + regression tests |
| Model artefact portability | **Not ready; must fix** | Phase 4 found joblib files reference `__main__.RareCategoryGrouper` | Move `RareCategoryGrouper` to an importable module before any training or model loading; do not serve current pickles |
| Approved RTO model | **Not ready (hard gate)** | No approved model; Phase 3 exploratory only; target mismatch; weak validation metrics (~0.66 ROC-AUC, ~0.24 PR-AUC) | Mature Indian COD data, retraining on Phase 5 target, frozen chronological validation/test, approval |
| Serving policy | **Ready** | Default disabled/503; exploratory only behind explicit non-production flag; health reflects state | Config flags and tests in implementation |
| Data | **Not ready** | Phase 1–2 prepared historical data documented; data acquisition plan exists | Real Indian merchant COD data with outcome timeline and extraction timestamps; no public dataset confirmed suitable |
| Privacy / logging | **Design partially ready; approvals missing** | Phase 5/6 define minimal logging, pseudonymisation caveat, prohibitions | Merchant/legal approval for logging fields, retention, key custody/rotation, legal basis; no legal-compliance claim |
| Customer history | **Not ready; deferred** | Design and leakage rules documented, including outcome-event cutoff | Data owner confirmation, online history lookup design, implementation and time-travel tests; not in v1 |
| Frontend | **Out of scope** | Current frontend untouched; calls old `/predict` only | Future separate RTO screen design; do not reuse product-return form |
| Documentation consistency | **Resolved in Phase 6 docs** | Contradictions table in `ARCHITECTURE_CONSISTENCY_REVIEW.md`; existing docs left unchanged, proposed edits listed | Optional follow-up edits to Phase 5 docs; treat Phase 6 canonical docs as authoritative |

---

## 3. Prerequisites for the first implementation phase

Before writing backend RTO code:

1. Accept `CANONICAL_FEATURE_SPEC.md` and `API_CONTRACT_FINAL.md` as the authoritative contract (superseding conflicting Phase 5 enum/error details).
2. Agree that no model will be served: `RTO_ENABLED` default false; with no loaded model, `/predict/rto` returns 503 and `/rto/health` reports `disabled`/`degraded`.
3. Create the new isolated layout (`backend/rto/` + `backend/rto_models/` manifest) without touching existing `/predict`, `/model-info`, `/health`, `ModelService`, existing schemas/models or frontend.
4. Plan the importable preprocessing module path for `RareCategoryGrouper` so future trained pipelines can load portably; do not copy or serve current `backend/ml/outputs/models/*.joblib`.
5. Confirm logging defaults: no raw customer key/PII in logs; restricted fields; no production traffic until merchant/legal approval.
6. Define tests proving existing product-return API behaviour is unchanged and that an RTO model loader rejects product-return artefacts.

No merchant decision is required to build the scaffold if it ships disabled and accepts no real traffic. Merchant/legal decisions are required before any real-order serving, data logging retention, or history features.

---

## 4. Suggested first implementation work packages (planning only; do not execute yet)

### WP1 — Schemas and canonical validation
- New `RtoPredictionRequest`/`RtoPredictionResponse` and error envelope per `API_CONTRACT_FINAL.md`.
- Canonical enums, strict types (bool vs number, finite floats, ≤2 decimals), extra forbid, future timestamp guard, currency guard, request size limit.
- Unit tests: every validation boundary, non-COD rejection, derived/extra field rejection, enum values, category length/empty/missing.
- **Done when:** all request/error schema tests pass; no product-return schema reused.

### WP2 — Isolated router with disabled/unavailable behaviour
- New router with `POST /predict/rto`, `GET /rto/model-info`, `GET /rto/health`.
- Default `RTO_ENABLED=false`: `/predict/rto` → 503 `RTO_DISABLED`; `/rto/model-info` → 503; `/rto/health` → 200 `disabled`.
- No model path yet; no changes to existing routes or app behaviour.
- Tests: exact status codes/envelopes; existing API tests untouched; no route registration collision.
- **Done when:** routes exist behind flag, return defined errors, and full existing test suite still passes unchanged.

### WP3 — RTO model service skeleton + metadata validation
- `RtoModelService` separate from `ModelService`; pinned `RTO_MODEL_VERSION`/`RTO_MODEL_DIR`; artefact SHA-256 check; metadata schema validation.
- Rejection tests: product-return metadata (`target: returned`), missing `cod_rto` marker, feature list mismatch (13 product-return fields), contract version mismatch, bad hash, model status not allowed to serve.
- Load failure → `/rto/health` `degraded`, `/predict/rto` 503; existing `/predict` still works.
- Internal-testing policy (`RTO_ALLOW_EXPLORATORY`, default false) implemented as guard only; no exploratory model bundled/served.
- **Done when:** tests prove a product-return model can never be loaded by the RTO service and no serving occurs by default.

### WP4 — Privacy-safe logging skeleton
- Structured prediction/error logs with allowed fields only (`prediction_id`, `request_id`, timestamp, model/contract version, opaque merchant ID, hashed order ref if needed, score, flag, warnings, latency, error code).
- Redaction tests: customer_key, PII strings, raw extra metadata not logged; note that hashing is pseudonymisation, not legal compliance.
- No persistence/retention policy activated until merchant/legal approval.
- **Done when:** logging tests pass with synthetic test payloads only (no new datasets, no real customer data).

### WP5 — Documentation and operations config
- Config names and defaults documented (`RTO_ENABLED`, `RTO_MODEL_DIR`/`RTO_MODEL_VERSION`, `RTO_ALLOW_EXPLORATORY`, `RTO_MAX_BODY_BYTES`).
- `/rto/model-info` implementation tested against a test-only metadata fixture (not a trained/served model); response includes target, features, vocabulary, fallback behaviour, status, limitations.
- **Done when:** operators can enable/disable safely; docs match tests.

**Explicitly out of scope for the first implementation phase:** training/retraining; real model serving; frontend changes; route changes to existing product-return API; real datasets; history aggregation; model deployment to production; automated interventions.

---

## 5. Gates before any real prediction serving

| Gate | Requirement | Owner | Status |
|---|---|---|---|
| G1 Contract/scaffold | WP1–WP5 complete; existing API regression tests pass | Engineering | Not started |
| G2 Artefact portability | Importable preprocessing module; versioned artefact directory + metadata; loader validation tests | ML engineering | Pending (Phase 4 issue open) |
| G3 Target-ready data | Mature Indian COD dataset with terminal outcome timestamps, extraction snapshots, verified provenance; Phase 1-style audit and maturity report approved | Data owner + ML | Blocked (no suitable public data; merchant needed) |
| G4 Model validation | Recursive retraining on Phase 5 target only; chronological validation; frozen mature test once; threshold selected on validation; report labelled exploratory; no maturity blockers | ML + product owner | Not started |
| G5 Approval | Model `model_status = approved` recorded with evidence; operating threshold and limitations accepted; no unapproved model exposed | Product owner + merchant | Not started |
| G6 Merchant/legal | Data-sharing/DPA, privacy notice/consent basis, logging retention, key custody, legal review; auth/integration agreed | Merchant + legal | Not started |
| G7 Pilot | Shadow mode only, no automated cancellations; monitoring; later outcome reconciliation; go/no-go | Merchant + engineering | Not started |

No real-order traffic should reach `/predict/rto` before G1–G6. The first implementation phase satisfies only **G1** (plus supports G2).

---

## 6. Risks and open issues

| Risk | Impact | Mitigation |
|---|---|---|
| Treating historical `isRTO` as completed RTO | Wrong label, misleading claims | Keep historical models labelled exploratory; new target only with terminal-status data |
| Serving exploratory model early | Bad merchant decisions / harm | Default disabled; 503; explicit non-prod flag only |
| Product-return model accidentally loaded via shared path/settings | Wrong target scored as RTO | Separate service/config/dir; loader rejects non-`cod_rto` artefacts; always-closed default |
| Enum mismatch between merchant data and canonical contract | Valid orders rejected or silently grouped | `/rto/model-info` publishes canonical values/levels; adapter mapping agreed with merchant; invalid vs unfamiliar rule tested |
| Missing `delivery_charge` path untested | Imputation relies on untrained missingness handling | Validate missing-input behaviour before approving model; consider requiring charge if always present |
| Not enough/immature Indian COD data | No defensible model | Merchant partnerships; two-snapshot maturity check; no training on synthetic data |
| Privacy/retention unclear | Legal/compliance harm | Merchant/legal approval; data minimisation; no raw PII/customer key logs; hashing not claimed as anonymisation/compliance |
| History leakage later | Inflated metrics | Point-in-time cutoff including outcome timestamps; time-travel tests; no history in v1 |
| Model portability bug repeats | Artefacts unusable | Importable preprocessing module; loader contract tests in WP3/G2 |
| Drift in production | Silent performance loss | Monitoring of inputs/scores; matured-outcome re-evaluation; versioned retraining only after approval |

---

## 7. Decisions still required

### Can be decided technically (within Phase 6 docs; no merchant input)
- External canonical enums/casing and mapping to training vocabularies.
- Invalid vs valid-unfamiliar category handling; fallback warnings.
- Server-derived indicator rules; rejecting client-supplied derived/outcome fields.
- Error envelope/status codes; no threshold query parameter in v1.
- Isolated RTO subsystem layout, fail-closed loader, default disabled serving, `/rto/health` contract.
- Phase 6 documents supersede conflicting Phase 5 specifics; existing Phase 5 documents left as-is with proposed changes recorded.

### Require data-owner confirmation
- Exact original meaning of historical `isRTO` and original export date/observation window.
- Status vocabulary and terminal-state definitions for future data.
- Availability/quality of dispatch/delivery/RTO/cancellation/extraction timestamps.
- Actual Indian COD dataset availability, volume, history depth, pseudonymous customer key.
- Whether any existing data can be corrected/reconciled to terminal statuses (do not assume).

### Require merchant/legal approval
- Mapping of merchant order types/sources/districts; whether `same_day` or extra channels must be supported.
- Which optional fields exist at placement; whether `delivery_charge` is always available.
- Logging fields, retention period, key custody/rotation, storage location, erasure and legal basis (DPDP/merchant legal review; no compliance claim from hashing).
- Whether history features are wanted, consent/legal basis for prior outcomes, online history lookup design.
- Operating threshold, missed-RTO vs false-alarm costs, review capacity, and model approval sign-off.
- Integration/auth model, latency, single/multi-merchant, pilot and shadow-mode participation, future frontend ownership.

---

## 8. Final readiness statement

RETRA's **design contract is now consistent enough to start the first backend implementation phase** for schemas, validation, isolated routing, model-service scaffolding, health/info and tests. It is **not ready to predict real orders** and must ship with serving disabled until mature Indian COD data, a properly targeted recalibrated/retrained model, merchant/legal approvals and a shadow pilot are complete. Nothing in this review is a claim of production readiness.
