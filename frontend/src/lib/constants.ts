import type { PredictionRequest } from "./types";

export type NumericFieldName =
  | "customer_age"
  | "past_purchase_count"
  | "past_return_rate"
  | "product_price"
  | "discount_percent"
  | "product_rating"
  | "session_length_minutes"
  | "num_product_views";

export type CategoryFieldName =
  | "device_type"
  | "product_category"
  | "shipping_method"
  | "payment_method";

export interface NumericFieldConfig {
  name: NumericFieldName;
  label: string;
  kind: "integer" | "decimal";
  min?: number;
  max?: number;
  step: number;
  hint: string;
  placeholder: string;
}

export interface SelectOption {
  value: string;
  label: string;
}

export interface CategoryFieldConfig {
  name: CategoryFieldName;
  label: string;
  hint: string;
  options: SelectOption[];
}

export const NUMERIC_FIELDS: NumericFieldConfig[] = [
  {
    name: "customer_age",
    label: "Customer age",
    kind: "integer",
    min: 18,
    max: 100,
    step: 1,
    hint: "Whole years, 18 to 100.",
    placeholder: "30",
  },
  {
    name: "past_purchase_count",
    label: "Past purchase count",
    kind: "integer",
    min: 1,
    step: 1,
    hint: "Whole number, at least 1.",
    placeholder: "8",
  },
  {
    name: "past_return_rate",
    label: "Past return rate",
    kind: "decimal",
    min: 0,
    max: 1,
    step: 0.01,
    hint: "Share of past orders returned, 0 to 1 (0.30 = 30%).",
    placeholder: "0.30",
  },
  {
    name: "product_price",
    label: "Product price",
    kind: "decimal",
    min: 0,
    step: 0.01,
    hint: "Price of the product, 0 or more. Same unit as the training data.",
    placeholder: "49.99",
  },
  {
    name: "discount_percent",
    label: "Discount percent",
    kind: "decimal",
    min: 0,
    max: 100,
    step: 0.1,
    hint: "Percent discount, 0 to 100.",
    placeholder: "20",
  },
  {
    name: "product_rating",
    label: "Product rating",
    kind: "decimal",
    min: 1,
    max: 5,
    step: 0.1,
    hint: "Rating from 1 to 5.",
    placeholder: "4.2",
  },
  {
    name: "session_length_minutes",
    label: "Session length (minutes)",
    kind: "decimal",
    min: 0,
    step: 0.1,
    hint: "Time spent on the site in minutes, 0 or more.",
    placeholder: "60",
  },
  {
    name: "num_product_views",
    label: "Number of product views",
    kind: "integer",
    min: 0,
    step: 1,
    hint: "Whole number of products viewed, 0 or more.",
    placeholder: "12",
  },
];

export const CATEGORY_FIELDS: CategoryFieldConfig[] = [
  {
    name: "device_type",
    label: "Device type",
    hint: "Device used to place the order.",
    options: [
      { value: "desktop", label: "Desktop" },
      { value: "mobile", label: "Mobile" },
      { value: "tablet", label: "Tablet" },
    ],
  },
  {
    name: "product_category",
    label: "Product category",
    hint: "Category of the product.",
    options: [
      { value: "beauty", label: "Beauty" },
      { value: "clothing", label: "Clothing" },
      { value: "electronics", label: "Electronics" },
      { value: "home", label: "Home" },
      { value: "sports", label: "Sports" },
      { value: "toys", label: "Toys" },
    ],
  },
  {
    name: "shipping_method",
    label: "Shipping method",
    hint: "Shipping option chosen for the order.",
    options: [
      { value: "express", label: "Express" },
      { value: "same_day", label: "Same day" },
      { value: "standard", label: "Standard" },
    ],
  },
  {
    name: "payment_method",
    label: "Payment method",
    hint: "How the customer pays for the order.",
    options: [
      { value: "apple_pay", label: "Apple Pay" },
      { value: "credit_card", label: "Credit card" },
      { value: "debit_card", label: "Debit card" },
      { value: "paypal", label: "PayPal" },
    ],
  },
];

export const COUPON_OPTIONS: SelectOption[] = [
  { value: "0", label: "No (0)" },
  { value: "1", label: "Yes (1)" },
];

export const FIELD_LABELS: Record<keyof PredictionRequest, string> = {
  customer_age: "Customer age",
  past_purchase_count: "Past purchase count",
  past_return_rate: "Past return rate",
  product_price: "Product price",
  discount_percent: "Discount percent",
  product_rating: "Product rating",
  session_length_minutes: "Session length (minutes)",
  num_product_views: "Number of product views",
  device_type: "Device type",
  product_category: "Product category",
  shipping_method: "Shipping method",
  payment_method: "Payment method",
  used_coupon: "Used coupon",
};

export const ALL_FEATURE_NAMES: (keyof PredictionRequest)[] = [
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
];

export function optionLabel(
  field: "device_type" | "product_category" | "shipping_method" | "payment_method",
  value: string,
): string {
  const config = CATEGORY_FIELDS.find((item) => item.name === field);
  return config?.options.find((option) => option.value === value)?.label ?? value;
}

export function couponLabel(value: number): string {
  return value === 1 ? "Yes" : "No";
}
