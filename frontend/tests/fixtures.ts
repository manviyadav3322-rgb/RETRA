import type {
  HealthResponse,
  HistoryEntry,
  ModelInfoResponse,
  PredictionRequest,
  PredictionResponse,
} from "@/lib/types";

export const VALID_ORDER: PredictionRequest = {
  customer_age: 30,
  past_purchase_count: 8,
  past_return_rate: 0.3,
  product_price: 49.99,
  discount_percent: 20,
  product_rating: 4.2,
  session_length_minutes: 60,
  num_product_views: 12,
  device_type: "mobile",
  product_category: "clothing",
  shipping_method: "express",
  payment_method: "credit_card",
  used_coupon: 1,
};

export const HEALTH_OK: HealthResponse = {
  status: "ok",
  api: "ok",
  model_loaded: true,
  model_file: "best_model.joblib",
  detail: null,
};

export const MODEL_INFO: ModelInfoResponse = {
  model_type: "RandomForestClassifier",
  model_artifact: "models/best_model.joblib",
  model_fit: "Best pipeline fit on the 80% training split (honest holdout model).",
  pipeline_steps: ["preprocessor", "classifier"],
  approved_features: [
    "customer_age",
    "past_purchase_count",
    "past_return_rate",
    "product_price",
    "discount_percent",
    "product_rating",
    "session_length_minutes",
    "num_product_views",
    "device_type",
    "product_category",
    "shipping_method",
    "payment_method",
    "used_coupon",
  ],
  feature_groups: {
    numeric: [
      "customer_age",
      "past_purchase_count",
      "past_return_rate",
      "product_price",
      "discount_percent",
      "product_rating",
      "session_length_minutes",
      "num_product_views",
    ],
    categorical: [
      "device_type",
      "product_category",
      "shipping_method",
      "payment_method",
    ],
    binary: ["used_coupon"],
  },
  excluded_features: {
    order_id: "Identifier only. Used for submission mapping, not prediction.",
    delivery_delay_days: "Actual delivery delay is not known before dispatch.",
  },
  target: {
    name: "returned",
    positive_class: "returned = 1 (customer returned the item)",
    description:
      "returned = 1 means the customer returned the product. It does not mean a shipment failed or came back to the warehouse. This is a customer-return model, not a COD RTO (return to origin) model.",
  },
  prediction_threshold: 0.4,
  threshold_tradeoff:
    "Default threshold is 0.4. It favors recall over precision: on the validation split it found 88.3% of returns, but only 49.7% of flagged orders were real returns. It flagged 84.3% of orders as likely returns while the actual return rate was 47.5%. Raise the threshold to reduce false positives. A high score is not proof that a customer will return the product.",
  validation_metrics: {
    note: "Holdout validation split (20% of train.csv). Values at threshold 0.5; test.csv was not used.",
    rows: 40000,
    roc_auc: 0.5924408590785725,
    precision: 0.5635100749604567,
    recall: 0.43162663295406656,
    f1: 0.48882923191648026,
    accuracy: 0.571575,
    confusion_matrix: {
      true_negative: 14669,
      false_positive: 6347,
      false_negative: 10790,
      true_positive: 8194,
    },
  },
  score_note:
    "Experimental return-risk score from the saved Random Forest pipeline. It is not verified as a calibrated probability of return.",
  limitations: [
    "Prototype only. Not production-validated and not reliable for real business decisions. Predicts customer product returns, not COD RTO.",
    "Validation ROC-AUC is about 0.592, only slightly above random guessing (0.50). The 13 features separate returns weakly.",
    "The return-risk score is experimental. It is not verified as a calibrated probability of return.",
  ],
};

export const PREDICTION_FLAGGED: PredictionResponse = {
  predicted_class: 1,
  predicted_label: "returned",
  return_risk_score: 0.616775,
  threshold_used: 0.4,
  score_note:
    "Experimental return-risk score from the saved Random Forest pipeline. It is not verified as a calibrated probability of return.",
  limitation_notice:
    "Prototype only. Not production-validated and not reliable for real business decisions. Predicts customer product returns, not COD RTO.",
};

export const PREDICTION_NOT_FLAGGED: PredictionResponse = {
  ...PREDICTION_FLAGGED,
  predicted_class: 0,
  predicted_label: "not_returned",
  return_risk_score: 0.2812,
};

export function makeEntry(
  id: string,
  result: PredictionResponse,
  input: PredictionRequest = VALID_ORDER,
  createdAt = "2026-12-24T10:00:00.000Z",
): HistoryEntry {
  return { id, createdAt, input, result };
}

export function mockJson(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  } as unknown as Response;
}
