import {
  CATEGORY_FIELDS,
  FIELD_LABELS,
  NUMERIC_FIELDS,
  type CategoryFieldName,
  type NumericFieldName,
} from "./constants";

export interface NumericRule {
  name: NumericFieldName;
  label: string;
  kind: "integer" | "decimal";
  min?: number;
  max?: number;
}

export interface CategoryRule {
  name: CategoryFieldName;
  label: string;
  options: string[];
}

export const ALLOWED_NUMERIC_RULES: NumericRule[] = NUMERIC_FIELDS.map((field) => ({
  name: field.name,
  label: FIELD_LABELS[field.name],
  kind: field.kind,
  min: field.min,
  max: field.max,
}));

export const ALLOWED_CATEGORY_RULES: CategoryRule[] = CATEGORY_FIELDS.map((field) => ({
  name: field.name,
  label: FIELD_LABELS[field.name],
  options: field.options.map((option) => option.value),
}));

export const ALLOWED_CATEGORY_VALUES: Record<CategoryFieldName, readonly string[]> = {
  device_type: ["desktop", "mobile", "tablet"],
  product_category: ["beauty", "clothing", "electronics", "home", "sports", "toys"],
  shipping_method: ["express", "same_day", "standard"],
  payment_method: ["apple_pay", "credit_card", "debit_card", "paypal"],
};
