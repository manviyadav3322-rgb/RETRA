# RETRA frontend

Next.js (App Router) + TypeScript + plain CSS frontend for RETRA. It connects
to the existing FastAPI backend, including the isolated COD Return-to-Origin
(RTO) API.

The existing product-return prototype is preserved. It predicts customer
product returns from the saved model. It is **not** a COD RTO model, is **not**
production-validated, and its return-risk score is not a verified probability.

Production RTO prediction is **disabled by default** because there is no
approved model trained on verified completed-RTO labels. The History page
shows the honest RTO service status and model information and never shows a
guessed score, fake confidence or percentage.

A separate, opt-in **Experimental COD RTO** path can serve the saved Phase 3
Logistic Regression baseline. It predicts the historical `isRTO` label from a
June 2019 Bangladesh dataset, its score is **not a calibrated probability**,
and it is **not trained on Indian merchant data**. It is for experimentation
and demonstration only, not operational order decisions. It is disabled unless
`RTO_EXPERIMENTAL_ENABLED=true`.

## Setup

```bash
cd frontend
cp .env.example .env.local
npm install
```

Start the frontend development server:

```bash
npm run dev
```

Open http://localhost:3000.

## Environment variables

Frontend:

- `NEXT_PUBLIC_API_BASE_URL` — backend base URL without a trailing slash.
  Defaults to `http://localhost:8000` when unset.
- Optional same-origin proxy: set `NEXT_PUBLIC_API_BASE_URL=/api` at build time.
  Next.js rewrites `/api/*` to `RTO_BACKEND_ORIGIN` (default
  `http://127.0.0.1:8000`). This helps in a hosted preview where
  `localhost:8000` is not reachable from the browser.

Backend RTO settings (all optional, defaults shown):

- `RTO_ENABLED=false`
- `RTO_ALLOW_EXPLORATORY=false`
- `RTO_MODEL_DIR=backend/rto_models`
- `RTO_MODEL_VERSION` (unset)
- `RTO_MERCHANT_CURRENCY=INR` (placeholder that needs merchant confirmation)
- `RTO_EXPERIMENTAL_ENABLED=false` — separate opt-in experimental path
- `RTO_EXPERIMENTAL_MODEL_PATH=backend/ml/outputs/models/logistic_regression.joblib`
- `RTO_EXPERIMENTAL_MODEL_SHA256=8627992135a33e7b427d0673029da13d940ae0d26cdd7ed89b1b9d635b28684d`

Do not enable exploratory serving for real orders. No approved RTO model is
bundled. The experimental path still requires the saved Phase 3 artifact and
does not weaken any production RTO approval or target check.

## Backend setup

From the repository root, in another terminal:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-api.txt
uvicorn app.main:app --reload --port 8000
```

The product-return API needs its model artifact at
`backend/models/best_model.joblib`. See `backend/API_README.md` for
provisioning and SHA-256 verification. The RTO API does not use that model and
stays disabled until an approved RTO model is configured in `backend/rto_models/`.

Run the backend tests from the repository root:

```bash
python3 -m pytest backend/tests -q
```

## Run both locally

1. Start the backend at `http://localhost:8000` with the command above.
2. Start the frontend at `http://localhost:3000` with `npm run dev`.
3. Open http://localhost:3000/analyse.
4. The `Product return` mode shows the existing 13-field form and posts to
   `/predict`.
5. Select `COD RTO` to use the canonical RTO form. It posts to `/predict/rto`,
   or to `/predict/rto/experimental` when the experimental path is enabled.
   RTO service status and model notices are on `/history`.

The existing backend CORS defaults allow `http://localhost:3000` and
`http://127.0.0.1:3000`. Override with `RTO_CORS_ORIGINS` if needed; do not use
wildcard origins in production.

## Routes and integration

- `/` — Landing: RETRA title, van call to action and cursor trail.
- `/analyse` — Order input page. It keeps the existing product-return form as
  the default mode and adds a separate **COD RTO** mode on the same page. Only
  one form is shown at a time.
  - Product-return mode keeps all 13 approved inputs and posts to `/predict`.
  - COD RTO mode uses the exact `rto-contract-v1` fields: `order_value`,
    optional `delivery_charge`, `order_type`, `order_source`, `district`,
    `is_cart_order`, `order_from_promotional_event` and `payment_method="cod"`.
    It does not ask for names, phone numbers, addresses, raw customer IDs or
    fields not available at placement.
  - The RTO form shows distinct idle, validating, loading, disabled, model
    unavailable, validation error and network error states.
  - A risk score is rendered only after a valid `200` response with the genuine
    RTO response shape. No other response shows a score. The score is labelled
    as not a probability and is never saved in product-return history.
  - When the backend sets `RTO_EXPERIMENTAL_ENABLED=true`, the COD RTO mode
    submits to `POST /predict/rto/experimental`. The experimental result is
    labelled **Experimental historical RTO risk score** and never shows
    confidence, accuracy, expected loss or a production review threshold.
  - The landing page and Analyse page do not show RTO notices or service status.
- `/result/[ref]` — Saved product-return prediction result.
- `/history` — Local product-return prediction history plus RTO service status
  and model notices. When the experimental path is enabled, this page shows the
  full **EXPERIMENTAL MODEL — NOT VALIDATED FOR PRODUCTION** notice, historical
  Bangladesh-label explanation, non-calibrated-score statement, model identity
  and SHA-256 hash.

## Expected RTO behaviour (current default)

- `GET /rto/health` returns `200` with `status: "disabled"`.
- `GET /rto/model-info` returns `503 RTO_DISABLED`.
- `POST /predict/rto` returns `503 RTO_DISABLED` for a valid order.
- The History page shows **Disabled**, states that no model is loaded, and
  shows **Model information is unavailable because RTO prediction is disabled.**
- No risk score, confidence, chart or fake result is shown.

When `RTO_ENABLED=true` but no valid approved model is loaded, health shows
**Degraded** and prediction shows **Model unavailable** with `503
RTO_MODEL_UNAVAILABLE`. If the backend cannot be reached, the UI shows
**Unavailable** and a network error.

## Scripts and verification

```bash
npm run dev        # development server on port 3000
npm run build      # production build
npm run start      # serve the production build
npm run lint       # ESLint
npm run typecheck  # TypeScript check (tsc --noEmit)
npm test           # Vitest tests
```

Run all frontend checks from `frontend/`:

```bash
npm test
npm run lint
npm run typecheck
npm run build
```

Verify the live integration with both servers running:

```bash
curl http://localhost:8000/rto/health
curl -i http://localhost:8000/rto/model-info
curl http://localhost:8000/rto/experimental/health
curl -i -X POST http://localhost:8000/predict/rto/experimental \
  -H 'Content-Type: application/json' \
  -d '{"order_value":1299,"delivery_charge":65,"order_type":"normal","order_source":"mobile-site","district":"Dhaka","is_cart_order":true,"order_from_promotional_event":false,"payment_method":"cod"}'
LIVE_API_URL=http://127.0.0.1:8000 npm test
```

The live tests are skipped when `LIVE_API_URL` is not set. They check the
existing product-return endpoints, the disabled production RTO states and the
separate experimental path (disabled by default, or a real prediction when the
backend enables it).

To run the backend with the experimental path enabled for a demo:

```bash
RTO_EXPERIMENTAL_ENABLED=true uvicorn app.main:app --port 8000
```

## Notes

- The prediction threshold is owned by the backend (product-return default
  0.4). The frontend sends no RTO threshold.
- Product-return history keeps the existing `localStorage` key
  `rtoshield.prediction-history.v1` and entry format so old predictions still
  open. RTO predictions are not stored there.
- Animations respect `prefers-reduced-motion`.
