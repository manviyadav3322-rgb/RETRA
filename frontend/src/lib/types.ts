export interface HealthResponse {
  status: "ok" | "degraded";
  api: string;
  model_loaded: boolean;
  model_file: string;
  detail: string | null;
}

export interface FeatureGroups {
  numeric: string[];
  categorical: string[];
  binary: string[];
}

export interface TargetDefinition {
  name: string;
  positive_class: string;
  description: string;
}

export interface ConfusionMatrix {
  true_negative: number;
  false_positive: number;
  false_negative: number;
  true_positive: number;
}

export interface ValidationMetrics {
  note?: string;
  rows?: number;
  roc_auc?: number;
  precision?: number;
  recall?: number;
  f1?: number;
  accuracy?: number;
  confusion_matrix?: ConfusionMatrix;
  [key: string]: unknown;
}

export interface ModelInfoResponse {
  model_type: string;
  model_artifact: string;
  model_fit: string;
  pipeline_steps: string[];
  approved_features: string[];
  feature_groups: FeatureGroups;
  excluded_features: Record<string, string>;
  target: TargetDefinition;
  prediction_threshold: number;
  threshold_tradeoff: string;
  validation_metrics: ValidationMetrics;
  score_note: string;
  limitations: string[];
}

export interface PredictionRequest {
  customer_age: number;
  past_purchase_count: number;
  past_return_rate: number;
  product_price: number;
  discount_percent: number;
  product_rating: number;
  session_length_minutes: number;
  num_product_views: number;
  device_type: "desktop" | "mobile" | "tablet";
  product_category: "beauty" | "clothing" | "electronics" | "home" | "sports" | "toys";
  shipping_method: "express" | "same_day" | "standard";
  payment_method: "apple_pay" | "credit_card" | "debit_card" | "paypal";
  used_coupon: 0 | 1;
}

export interface PredictionResponse {
  predicted_class: number;
  predicted_label: "not_returned" | "returned";
  return_risk_score: number;
  threshold_used: number;
  score_note: string;
  limitation_notice: string;
}

export interface HistoryEntry {
  id: string;
  createdAt: string;
  input: PredictionRequest;
  result: PredictionResponse;
}

export type FieldErrors = Partial<Record<keyof PredictionRequest, string>> & {
  form?: string;
  threshold?: string;
  [key: string]: string | undefined;
};

// Canonical COD RTO contract (`rto-contract-v1`). Keep separate from the
// product-return types above.
export type RtoOrderType = "normal" | "express" | "unknown";
export type RtoOrderSource = "android" | "mobile-site" | "desktop" | "other" | "unknown";
export type RtoModelStatus = "exploratory" | "candidate" | "approved";

export interface RtoPredictionRequest {
  order_value: number;
  delivery_charge?: number;
  order_type: RtoOrderType;
  order_source: RtoOrderSource;
  district: string;
  is_cart_order: boolean;
  order_from_promotional_event: boolean;
  payment_method: "cod";
}

export interface RtoWarning {
  code: string;
  message: string;
  fields?: string[] | null;
}

export interface RtoExplanationReason {
  feature: string;
  value?: string | number | boolean | null;
  direction: "higher_risk" | "lower_risk";
  strength: "low" | "medium" | "high";
  detail: string;
}

export interface RtoExplanation {
  method: string;
  explanation_version: string;
  top_reasons: RtoExplanationReason[];
}

export interface RtoPredictionResponse {
  prediction_id: string;
  order_id: string | null;
  contract_version: string;
  model_name: string;
  model_version: string;
  model_status: RtoModelStatus;
  target: "cod_rto";
  prediction_timestamp: string;
  risk_score: number;
  threshold_used: number;
  flagged_for_review: boolean;
  risk_band: "lower" | "elevated" | "higher" | null;
  score_semantics: string;
  explanation: RtoExplanation | null;
  warnings: RtoWarning[];
  ignored_fields: string[];
  limitations: string[];
}

export interface RtoHealthResponse {
  service: "retra-rto";
  status: "ok" | "degraded" | "disabled";
  model_loaded: boolean;
  model_version: string | null;
  contract_version: string;
  model_status: string | null;
  detail: string | null;
}

export interface RtoModelInfoResponse {
  model_name: string;
  model_version: string;
  contract_version: string;
  model_status: RtoModelStatus;
  target: {
    name: "cod_rto";
    positive_class: string;
    negative_class: string;
    description: string;
    excluded_or_unresolved: string[];
    definition_version: string;
    reference: string;
  };
  training_period: Record<string, unknown>;
  feature_list: string[];
  input_schema: Record<string, unknown>;
  category_vocabulary: Record<string, unknown>;
  threshold_used: number;
  score_semantics: string;
  calibration_status: string;
  explanation: Record<string, unknown> | null;
  evaluation_summary: Record<string, unknown>;
  limitations: string[];
  approval: Record<string, unknown> | null;
}

// Separate opt-in experimental path for the saved Phase 3 historical-isRTO
// baseline. Keep distinct from the production RTO contract above.
export interface RtoExperimentalHealthResponse {
  service: "retra-rto-experimental";
  status: "ok" | "degraded" | "disabled";
  enabled: boolean;
  model_loaded: boolean;
  model_version: string | null;
  model_status: "exploratory" | null;
  artifact_filename: string | null;
  artifact_sha256: string | null;
  experimental_notice: string;
  training_note: string;
  detail: string | null;
}

export interface RtoExperimentalPredictionResponse {
  prediction_id: string;
  order_id: string | null;
  contract_version: string;
  model_name: string;
  model_version: string;
  model_status: "exploratory";
  experimental: true;
  target: "historical_is_rto";
  experimental_notice: string;
  prediction_timestamp: string;
  risk_score: number;
  score_label: "Experimental historical RTO risk score";
  score_semantics: string;
  warnings: RtoWarning[];
  ignored_fields: string[];
  limitations: string[];
}

export type RtoFieldErrors = Partial<Record<keyof RtoPredictionRequest, string>> & {
  form?: string;
  [key: string]: string | undefined;
};
