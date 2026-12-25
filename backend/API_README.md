# RTOShield API (prototype)

FastAPI service for the saved Random Forest customer-return model
(`models/best_model.joblib`). It predicts customer product returns. It is **not**
a COD RTO model, is **not** production-validated, and its return-risk score is
**not** verified as a calibrated probability.

## Setup

Run these commands from the `backend/` folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-api.txt
uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000/docs for the interactive docs.

Run the tests:

```bash
pytest tests -q
```

## Model artifact provisioning

The existing product-return API requires a separate model artifact at
`backend/models/best_model.joblib` (from the `backend/` folder:
`models/best_model.joblib`). Model binaries are excluded from Git because they
are large. The matching metadata file `backend/models/model_metadata.json` is
included in Git.

Obtain the approved artifact from the project owner or the approved internal
storage location. There is no public download URL, and no model file is
published with this repository. Do not use an artifact from an unknown source.

Expected location and current reference details:

- Path: `backend/models/best_model.joblib`
- Size: 61,147,436 bytes
- SHA-256: `b9dcd64764d17af6e52011c6be81e64dbe33ea9bfa06930ac244afeb7afdcd56`

Verify the SHA-256 checksum before starting the API or running backend tests:

```bash
sha256sum backend/models/best_model.joblib
# macOS: shasum -a 256 backend/models/best_model.joblib
# Windows PowerShell: Get-FileHash backend\models\best_model.joblib -Algorithm SHA256
```

The computed checksum must match the approved artifact checksum above. If it
does not match, do not serve the model: obtain the approved artifact again.
When a new approved artifact replaces this one, update the checksum in the
release record and this document.

Without the artifact, `GET /health` reports `degraded`, and `GET /model-info`
and `POST /predict` return HTTP 503. The separate RTO endpoints are unaffected
and stay disabled by default.

## Endpoints

- `GET /health` — API status and model availability.
- `GET /model-info` — model type, 13 approved features, target definition,
  threshold, validation metrics, and limitations.
- `POST /predict` — one order. All 13 features are required. Missing, extra,
  invalid, or out-of-range values return HTTP 422 with the field name and reason.

### Example

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "customer_age": 30,
    "past_purchase_count": 8,
    "past_return_rate": 0.30,
    "product_price": 49.99,
    "discount_percent": 20.0,
    "product_rating": 4.2,
    "session_length_minutes": 60.0,
    "num_product_views": 12,
    "device_type": "mobile",
    "product_category": "clothing",
    "shipping_method": "express",
    "payment_method": "credit_card",
    "used_coupon": 1
  }'
```

Allowed category values: `device_type` = desktop, mobile, tablet;
`product_category` = beauty, clothing, electronics, home, sports, toys;
`shipping_method` = express, same_day, standard;
`payment_method` = apple_pay, credit_card, debit_card, paypal.
`used_coupon` must be 0 or 1.

### Threshold

The default threshold is **0.4**. Change it with the query parameter
`?threshold=0.5` or the environment variable `RTO_RETURN_THRESHOLD`.

At 0.4, the model favors recall. On validation data it found 88.3% of returns,
but only 49.7% of flagged orders were real returns. It flagged 84.3% of orders
while the actual return rate was 47.5%. Raise the threshold to reduce false
positives.

### CORS

Local frontend origins `http://localhost:3000`, `http://127.0.0.1:3000`,
`http://localhost:5173`, and `http://127.0.0.1:5173` are allowed. Override with
a comma-separated `RTO_CORS_ORIGINS` environment variable.
