# RETRA frontend

Next.js (App Router) + TypeScript + plain CSS frontend for the existing RTOShield
FastAPI customer-return prototype. The UI is a React port of the RETRA prototype.

RETRA predicts **customer product returns**. It is **not** a COD RTO system and is
**not** production-validated. The return-risk score is experimental and is not
a verified probability.

## Setup

```bash
cd frontend
cp .env.example .env.local
npm install
npm run dev
```

Open http://localhost:3000. The backend must run at the URL in
`NEXT_PUBLIC_API_BASE_URL` (default `http://localhost:8000`).

## Backend

From the repository root, in another terminal:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-api.txt
uvicorn app.main:app --reload --port 8000
```

## Scripts

```bash
npm run dev        # development server on port 3000
npm run build      # production build
npm run start      # serve the production build
npm run lint       # ESLint
npm run typecheck  # TypeScript check (tsc --noEmit)
npm test           # Vitest tests
```

## Routes

- `/` — Landing: RETRA title, the van call to action (the van loads a parcel and
  drives off, then opens `/analyse`) and the cursor parcel/coin trail.
- `/analyse` — the 13 approved inputs in four groups (Customer profile, Product
  details, Shopping behaviour, Order fulfilment). Validates before POST
  `/predict`. Past return rate is entered as a percent and sent as a share (0–1).
- `/result/[ref]` — the saved prediction id is the ref. Shows the experimental
  return-risk score out of 100, predicted outcome, road-style track and order
  summary for all 13 inputs.
- `/history` — compact list of predictions saved in this browser; every entry
  opens `/result/[ref]`.

Navigation shows only Home, Analyse and History.

## Configuration

- `NEXT_PUBLIC_API_BASE_URL` — backend base URL (no trailing slash).
- Optional proxy mode: set `NEXT_PUBLIC_API_BASE_URL=/api` at build time to send
  API calls through the same origin. Next.js rewrites `/api/*` to
  `RTO_BACKEND_ORIGIN` (default `http://127.0.0.1:8000`). This is useful in a
  hosted preview where `localhost:8000` is not reachable from the browser.
- The prediction threshold is owned by the backend (default 0.4).
- History keeps the existing `localStorage` key `rtoshield.prediction-history.v1`
  and entry format (`id`, `createdAt`, `input`, `result`), so old predictions
  still open. It is never sent to the backend.
- Animations respect `prefers-reduced-motion`.
