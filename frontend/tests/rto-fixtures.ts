import type {
  RtoExperimentalHealthResponse,
  RtoExperimentalPredictionResponse,
  RtoHealthResponse,
  RtoModelInfoResponse,
  RtoPredictionRequest,
  RtoPredictionResponse,
} from "@/lib/types";

/**
 * Test-only fixtures. They are not real model output or real model metadata.
 * UI tests use them only to verify how the frontend handles API responses.
 */
export const RTO_ORDER: RtoPredictionRequest = {
  order_value: 1299,
  delivery_charge: 65,
  order_type: "normal",
  order_source: "mobile-site",
  district: "Pune",
  is_cart_order: true,
  order_from_promotional_event: false,
  payment_method: "cod",
};

export const RTO_ORDER_WITHOUT_DELIVERY: RtoPredictionRequest = {
  order_value: 1299,
  order_type: "normal",
  order_source: "mobile-site",
  district: "Pune",
  is_cart_order: true,
  order_from_promotional_event: false,
  payment_method: "cod",
};

export const RTO_HEALTH_DISABLED: RtoHealthResponse = {
  service: "retra-rto",
  status: "disabled",
  model_loaded: false,
  model_version: null,
  contract_version: "rto-contract-v1",
  model_status: null,
  detail: "RTO prediction is disabled. No approved RTO model is configured.",
};

export const RTO_HEALTH_DEGRADED: RtoHealthResponse = {
  service: "retra-rto",
  status: "degraded",
  model_loaded: false,
  model_version: null,
  contract_version: "rto-contract-v1",
  model_status: null,
  detail: "RTO model is not configured.",
};

export const RTO_HEALTH_OK: RtoHealthResponse = {
  service: "retra-rto",
  status: "ok",
  model_loaded: true,
  model_version: "test-fixture-v1",
  contract_version: "rto-contract-v1",
  model_status: "approved",
  detail: null,
};

export const RTO_MODEL_INFO: RtoModelInfoResponse = {
  model_name: "retra-cod-rto",
  model_version: "test-fixture-v1",
  contract_version: "rto-contract-v1",
  model_status: "approved",
  target: {
    name: "cod_rto",
    positive_class: "is_rto = 1: dispatched COD order with completed RTO",
    negative_class: "is_rto = 0: dispatched COD order with confirmed delivery",
    description: "Test fixture target description; not a real model.",
    excluded_or_unresolved: ["test_fixture"],
    definition_version: "rto-target-v1",
    reference: "backend/ml/TARGET_DEFINITION.md",
  },
  training_period: { note: "Test fixture only; not real training data." },
  feature_list: [
    "order_value",
    "zero_order_value",
    "delivery_charge",
    "delivery_charge_missing",
    "order_type",
    "order_source",
    "district",
    "is_cart_order",
    "order_from_promotional_event",
  ],
  input_schema: { note: "Test fixture only." },
  category_vocabulary: {},
  threshold_used: 0.35,
  score_semantics: "Test fixture score. Not a probability.",
  calibration_status: "not_calibrated",
  explanation: null,
  evaluation_summary: { note: "Test fixture only; not a real evaluation." },
  limitations: ["Test fixture only; not a real model."],
  approval: { approved_by: "test-fixture", approved_at: "2026-01-01T00:00:00Z" },
};

export const RTO_EXPERIMENTAL_HEALTH_DISABLED: RtoExperimentalHealthResponse = {
  service: "retra-rto-experimental",
  status: "disabled",
  enabled: false,
  model_loaded: false,
  model_version: null,
  model_status: null,
  artifact_filename: null,
  artifact_sha256: null,
  experimental_notice: "EXPERIMENTAL MODEL — NOT VALIDATED FOR PRODUCTION",
  training_note: "Test fixture only; not real training data.",
  detail: "Experimental RTO prediction is disabled.",
};

export const RTO_EXPERIMENTAL_HEALTH_OK: RtoExperimentalHealthResponse = {
  service: "retra-rto-experimental",
  status: "ok",
  enabled: true,
  model_loaded: true,
  model_version: "test-experimental-fixture-v1",
  model_status: "exploratory",
  artifact_filename: "test-fixture.joblib",
  artifact_sha256: "a".repeat(64),
  experimental_notice: "EXPERIMENTAL MODEL — NOT VALIDATED FOR PRODUCTION",
  training_note: "Test fixture only; not real training data.",
  detail: null,
};

export const RTO_EXPERIMENTAL_PREDICTION: RtoExperimentalPredictionResponse = {
  prediction_id: "test-experimental-prediction-1",
  order_id: null,
  contract_version: "rto-contract-v1",
  model_name: "retra-cod-rto",
  model_version: "test-experimental-fixture-v1",
  model_status: "exploratory",
  experimental: true,
  target: "historical_is_rto",
  experimental_notice: "EXPERIMENTAL MODEL — NOT VALIDATED FOR PRODUCTION",
  prediction_timestamp: "2026-12-25T10:00:00Z",
  risk_score: 0.437,
  score_label: "Experimental historical RTO risk score",
  score_semantics:
    "Test fixture score. Not a calibrated probability and not trained on Indian merchant data.",
  warnings: [],
  ignored_fields: [],
  limitations: [
    "Test fixture only; not a real model.",
    "Not validated for production.",
  ],
};

export const RTO_PREDICTION: RtoPredictionResponse = {
  prediction_id: "test-prediction-1",
  order_id: null,
  contract_version: "rto-contract-v1",
  model_name: "retra-cod-rto",
  model_version: "test-fixture-v1",
  model_status: "approved",
  target: "cod_rto",
  prediction_timestamp: "2026-12-25T10:00:00Z",
  risk_score: 0.734,
  threshold_used: 0.35,
  flagged_for_review: true,
  risk_band: null,
  score_semantics: "Test fixture score. Not a probability.",
  explanation: null,
  warnings: [
    {
      code: "unseen_category_fallback",
      fields: ["district"],
      message: "District mapped to the stored fallback category.",
    },
  ],
  ignored_fields: [],
  limitations: ["Test fixture only; not a real model."],
};
