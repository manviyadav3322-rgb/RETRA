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
