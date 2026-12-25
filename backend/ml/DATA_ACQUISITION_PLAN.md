# RETRA — Data Acquisition Plan (Matured Indian COD Order Data)

**Status:** planning document only. No data was acquired, downloaded or fabricated in this phase.
**Goal:** obtain real, matured, Indian COD order data with placement-time features and delivery/RTO outcome timestamps, in enough volume and time span to build honest chronological training and test sets.

> **Honest starting point:** the current dataset (`files/RTOdata.csv`) is a **Bangladesh-market** dataset from June 2019 (districts such as Dhaka, Gazipur, Chittagong; June 1–26 only). It has been useful for learning the pipeline, but it cannot support an Indian COD RTO model and its outcome maturity is unknown. Phase 3 models are exploratory only.

---

## 1. What data RETRA actually needs

### 1.1 Minimum viable dataset

| Requirement | Detail | Why |
|---|---|---|
| Market | India (INR, Indian states/districts/pincode service areas, Indian courier network) | Current data is Bangladesh; district/courier behaviour does not transfer |
| Scope | COD orders only (prepaid kept separately for context or excluded) | Different risk and target |
| Unit | One row per order (with an event/status timeline or event table joined by order/shipment ID) | Order-level prediction and outcome tracking |
| Time span | Multiple months, ideally **6–12+ months** of consecutive orders | Seasonality, weekdays, festivals, drift; 26 days is far too short |
| Volume | Planning target: at least **10,000+ dispatched COD orders** and **1,500+ resolved RTO events** in the mature training/validation window, with a separate later mature test period | Phase 3 had 1,510 RTO total over 26 days and still weak signal; small samples give unstable estimates. Treat as a minimum planning target, not a statistical guarantee |
| Prediction-time features | Placement timestamp, COD payment, order value/COD amount, delivery charge, order type, order source, district/pincode area, cart/promo flags, product category (optional), customer pseudonymous key (optional, for future history), courier assignment only if assigned before dispatch | Must be known at placement |
| Outcome timeline | Dispatched, delivered, RTO initiated, RTO completed, pre-dispatch cancelled, delivery attempt failed, post-delivery return, with timestamps | Required for the new target definition (`TARGET_DEFINITION.md`) |
| Snapshot metadata | `extracted_at` (export timestamp), snapshot ID; ideally repeated exports | Required to measure and verify label maturity |
| Provenance | Written source, permission/licence, market, date range, whether real or synthetic, collection method | Prevents accidentally using synthetic or mislabelled data |

### 1.2 Required schema fields

At placement (available before prediction; see `DATA_CONTRACT.md` and `feature_policy.md`):
- `order_ref` (pseudonymous), `placed_at` (with time zone), `payment_method` (COD / subtype), `order_value`, `cod_amount` (if partial COD), `delivery_charge`, `order_type` (standard/express/same-day), `order_source` (app/web/android/ios/marketplace/social), `district`/state/pincode (canonical), `is_cart_order`, `order_from_promotional_event`, optional product category/item count.
- `customer_key` (pseudonymous, merchant-scoped, for future history; never a raw identifier as feature).

Outcome / operations fields (labels and audit only, never model inputs):
- `dispatched_at`, `delivered_at`, `rto_initiated_at`, `rto_completed_at`, `cancelled_at`, `pre_dispatch_cancel_flag`, `post_delivery_return_at`, `last_event_at`, `last_status`, raw status text, courier/AWB (hashed or internal), `extracted_at`.
- If available: warehouse/pincode origin, courier assigned *before* dispatch prediction point (only usable if really known at placement), COD remittance confirmation.

Do **not** collect: names, phone numbers, emails, full street addresses, payment credentials. Use merchant-pseudonymised customer keys and district/pincode-level geography.

---

## 2. Public data landscape (checked December 2026)

Searches covered GitHub, Kaggle and academic papers for order-level Indian COD RTO data. Summary of what actually exists:

| Source | What it is | Suitable for RETRA? | Caveats |
|---|---|---|---|
| `Rezwanul-Haque/RTO_Classification` (this workspace's `RTOdata.csv`) | 10,000 orders, June 2019, **Bangladesh** market, public GitHub (MIT repo, data provenance not independently verified) | Pipeline practice only | Not Indian; 26 days; no outcome/export timestamps; `isRTO` Yes/No with unknown maturity |
| Kaggle "meesho order data" (`sahilr05/meesho-orders`) | Small seller-style export (about a few hundred rows; file ~11.6 kB), Aug 2022, order statuses include Delivered / RTO / Cancelled, order date, state/pincode, price | **Not usable for modelling** | Far too small; no customer history or COD payment field; no placement time-of-day or outcome timestamps; licence "Data files © Original Authors"; provenance/consent unverified. Could only illustrate a status vocabulary after licence check |
| Kaggle "India E-commerce Orders & Returns 2024–2026" | Explicitly a **fictional/synthetic** Indian marketplace dataset for EDA and return prediction | Not for real model evidence | Synthetic; mainly post-delivery returns; cannot be used for real performance claims |
| GitHub `AkshatRastogi-Analyst/ecommerce-cod-rto-analysis` | 720-row aggregated monthly/state/category dataset summing 145,000 orders (FY2025-26) | Not order-level, not usable | Aggregated; appears constructed/synthetic-style; no order timeline or customer features |
| GitHub `rahuljolly01/shiprocket-rto-analysis` | Simulated 180,000 shipments calibrated to published benchmarks | Pipeline/experiment design practice only | README explicitly says the dataset is simulated; not real shipments |
| GitHub `G26karthik/Nishchay` | Agent-based simulator; README states "There is no public dataset of real Indian COD delivery outcomes", also uses a separate real transaction dataset for some evaluation | Not RTO ground truth | Explicitly confirms the public gap; simulated RTO labels |
| Flipkart research paper "Social Re-Identification Assisted RTO Detection for E-Commerce" (WWW 2023 workshop) | Real private Flipkart COD control-set data: 6,881 orders, 2,121 users, Nov 2021–Apr 2022, 32% RTO, first 5 months train / 1 month test | **Not obtainable publicly** | Private platform data; authors only. Shows an ideal design (6 months, chronological split) |

**Conclusion:** no verified public, order-level, Indian COD RTO dataset with placement features, customer history and matured delivery/RTO timestamps was found. Several public "Indian" datasets are synthetic, aggregated, or tiny. None should be used as evidence of real performance. Any future candidate must be checked independently for provenance, licence, realism and field availability before use.

---

## 3. Primary acquisition route: merchant partnerships (real data)

The realistic route is direct partnership with Indian D2C/COD merchants, ideally those shipping through aggregators (Shiprocket, Delhivery, Blue Dart, DTDC, iThink, etc.) so status events exist. Specifics:

### 3.1 Target partners
- Small-to-mid Indian D2C sellers with meaningful COD share (for example fashion, footwear, accessories, home goods), shipping with tracked courier statuses.
- Prioritise merchants whose order system (Shopify/WooCommerce/custom OMS) records placement timestamp, order source, shipping charge, payment method, and whose courier integration exposes status history (dispatched, delivered, RTO initiated/completed, cancelled).
- Start with 1–2 pilot merchants; avoid pooling different merchants/markets until consistency and base-rate comparability are checked.

### 3.2 What to request from each merchant
1. **Data sharing / processing agreement** (purpose: RTO risk research; pseudonymous data; retention; no onward sharing; compliance with Indian DPDP Act and merchant's policies).
2. **Retrospective export** covering 12–24 months of COD orders, or at least 6–12 months, with:
   - order placement timestamp (with time zone), payment method/subtype, order value, COD amount, delivery charge, shipping service, order source, state/district/pincode area, cart/promo flags, product category (if present), pseudonymised customer key and account tenure (if available).
   - full status history or at minimum: dispatched_at, delivered_at, rto_initiated_at, rto_completed_at, cancelled_at + cancellation stage (before/after dispatch), delivery attempts, post-delivery return/refund flags, raw status labels, courier name.
   - `extracted_at` for the snapshot; ideally **two exports taken several weeks apart** for maturity comparison.
3. **Agreed status mapping** from the merchant's raw values to the canonical states in `TARGET_DEFINITION.md`.
4. **Later/ongoing feed** (optional) or periodic re-export to capture late-arriving outcomes and actual prediction/outcome logs for a pilot.

### 3.3 Data quality gates before use (repeat Phase 1–2 discipline)
- Verify provenance: real orders, not demo/test orders; confirm date range and export timestamp.
- Run Phase 1-style audit (missing, duplicates, invalid values, status vocabulary, timestamp ordering) and a maturity audit (`TARGET_DEFINITION.md`).
- Check volume: enough resolved events for chronological train/validation/test; otherwise continue collection and do not model yet.
- Check label flips between extraction snapshots; unresolved negatives are excluded, never set to 0.
- Verify time zone and timestamp integrity (Phase 1 found a systematic −6 h offset in the old data; do not repeat that mistake).
- Confirm market/currency and that district/pincode sampling covers delivery footprint without exposing personal data.
- Only then proceed to feature engineering, a frozen chronological split on mature periods, and model training.

### 3.4 Practical pilot design
1. **Weeks 1–2:** define schema, data agreement, preferred export format (CSV/Parquet or API extracts from merchant's system; no scraping).
2. **Weeks 2–4:** receive retrospective export + extraction metadata; audit; map statuses; measure time-to-outcome and unresolved rate.
3. **Weeks 4–8:** if data is sufficient and mature, build prepared dataset and rerun baselines; keep a later mature period untouched as final test.
4. **Weeks 8–12:** shadow-mode pilot: call `/predict/rto` in a test/limited mode without automated interventions, log predictions, reconcile matured outcomes later. Shadow mode must not make cancellation decisions.
5. **After pilot:** decide threshold/intervention only with merchant input on costs and review capacity; separate approval required before any production-facing use.

---

## 4. Alternative and complementary routes

| Route | Potential | Limits / what to verify |
|---|---|---|
| **Logistics aggregator / courier account APIs** (via merchant authorisation) | Real events for dispatched/delivered/RTO initiated/completed with timestamps | Shipment-level data lacks placement-time features (order source, promo, customer history) and may lack COD amount; join with merchant order data. API terms and data-sharing permission needed. |
| **Open e-commerce platforms / SaaS partner** | Aggregated or platform data via merchant apps | Individual seller data only; cross-merchant aggregation needs platform approval; market/currency comparability issues. |
| **Industry reports / published benchmarks** (for example public prospectuses with COD success rates) | Contextual priors, sanity checks | Aggregate rates only, no labels/features; cannot train or evaluate a model. Do not convert aggregate stats into synthetic "real" data. |
| **Synthetic datasets** (Kaggle India e-commerce synthetic, simulators) | Pipeline/UI/contract testing, example status schemas | **Never** for reported RTO performance or model acceptance; must be labelled synthetic if used for engineering tests. |
| **Academic collaboration** | Possibly access to private datasets under agreement | Must check ethics/privacy rules and licence; Flipkart paper data is not public. |

---

## 5. Timeline and responsibilities

| Step | Owner | Output |
|---|---|---|
| Approve target definition, contract and privacy approach | Product owner + merchant + legal | Written sign-off |
| Identify 1–2 pilot merchants; sign data agreement | Product owner / founder | Signed DPA/data-sharing agreement |
| Export retrospective COD orders + status history (+ second snapshot later) | Merchant data/ops team | CSV/Parquet + `extracted_at` + status mapping |
| Data audit and maturity measurement | ML engineer | Phase 1-style audit report + maturity report (unresolved rate, time-to-outcome, flips) |
| If gates pass: prepare dataset, feature pipeline, chronological splits on mature periods | ML engineer | Prepared data + leakage audit + evaluation plan |
| Baseline models on real data, frozen mature test once | ML engineer | Exploratory report; approval review |
| Shadow pilot via `/predict/rto` (internal flag) | Engineering + merchant ops | Logs, latency, monitoring report |
| Approval / kill criteria | Product owner + merchant | Go/no-go decision |

No promises of model performance or savings should be made before mature real data is audited.

---

## 6. Decisions needed from the merchant / data owner

1. Willingness to share real COD order data under a written agreement, and which export route (system export, data warehouse, API).
2. Exact available fields and history depth (months, order volumes, COD share, RTO counts).
3. Status vocabulary with definitions for dispatched, delivered, RTO initiated/completed, pre-dispatch cancelled, delivery attempts, lost/damaged, post-delivery returns.
4. Timestamp availability/quality and time zone for placement and each status; can `extracted_at` be included and snapshots repeated?
5. Can a stable pseudonymous customer key be supplied for future customer-history features (and retention/consent rules)?
6. Whether courier assignment is known before dispatch and can be included only if genuinely available at placement.
7. Market/currency and geographical granularity (state/district/pincode area), and whether full addresses must be excluded.
8. Indian legal/compliance requirements and data-processing agreement terms; retention and deletion rules.
9. Operational inputs for thresholds later: cost of missed RTO, false-alarm cost, daily manual review capacity.
10. Willingness to run a shadow-mode pilot and later provide matured outcome reconciliation.

---

## 7. Summary of the public-data check

- **Real, public, Indian, order-level COD RTO datasets with outcome timestamps:** not found.
- **Public datasets that exist:** an older Bangladesh dataset here (small, single month, no outcome timestamps); tiny seller exports with limited fields and unclear licence; multiple explicitly synthetic Indian datasets and simulators.
- **Therefore:** acquisition must be merchant-led and real. Synthetic or non-Indian data can test pipelines but cannot justify RETRA predictions or claims about Indian COD RTO risk.
