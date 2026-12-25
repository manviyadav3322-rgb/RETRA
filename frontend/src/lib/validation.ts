import {
  ALLOWED_CATEGORY_RULES,
  ALLOWED_NUMERIC_RULES,
} from "./validationRules";
import type { FieldErrors, PredictionRequest } from "./types";

export type FormValues = { [K in keyof PredictionRequest]: string };

export const EMPTY_FORM_VALUES: FormValues = {
  customer_age: "",
  past_purchase_count: "",
  past_return_rate: "",
  product_price: "",
  discount_percent: "",
  product_rating: "",
  session_length_minutes: "",
  num_product_views: "",
  device_type: "",
  product_category: "",
  shipping_method: "",
  payment_method: "",
  used_coupon: "",
};

export type ValidationResult =
  | { ok: true; data: PredictionRequest; errors: FieldErrors }
  | { ok: false; data: null; errors: FieldErrors };

const NUMBER_PATTERN = /^-?\d+(\.\d+)?$/;

export function validateOrderForm(values: FormValues): ValidationResult {
  const errors: FieldErrors = {};

  for (const rule of ALLOWED_NUMERIC_RULES) {
    const raw = values[rule.name].trim();
    if (raw === "") {
      errors[rule.name] = `${rule.label} is required.`;
      continue;
    }
    if (!NUMBER_PATTERN.test(raw)) {
      errors[rule.name] =
        rule.kind === "integer"
          ? `${rule.label} must be a whole number.`
          : `${rule.label} must be a number.`;
      continue;
    }
    const number = Number(raw);
    if (!Number.isFinite(number)) {
      errors[rule.name] = `${rule.label} must be a number.`;
      continue;
    }
    if (rule.kind === "integer" && !Number.isInteger(number)) {
      errors[rule.name] = `${rule.label} must be a whole number.`;
      continue;
    }
    if (rule.min !== undefined && rule.max !== undefined) {
      if (number < rule.min || number > rule.max) {
        errors[rule.name] = `${rule.label} must be between ${rule.min} and ${rule.max}.`;
        continue;
      }
    } else if (rule.min !== undefined && number < rule.min) {
      errors[rule.name] = `${rule.label} must be at least ${rule.min}.`;
      continue;
    }
  }

  for (const rule of ALLOWED_CATEGORY_RULES) {
    const raw = values[rule.name];
    if (!raw) {
      errors[rule.name] = `${rule.label} is required.`;
    } else if (!rule.options.includes(raw)) {
      errors[rule.name] = `Choose a valid option for ${rule.label.toLowerCase()}.`;
    }
  }

  const coupon = values.used_coupon;
  if (!coupon) {
    errors.used_coupon = "Used coupon is required.";
  } else if (coupon !== "0" && coupon !== "1") {
    errors.used_coupon = "Used coupon must be 0 (no) or 1 (yes).";
  }

  if (Object.keys(errors).length > 0) {
    return { ok: false, data: null, errors };
  }

  const data: PredictionRequest = {
    customer_age: Number(values.customer_age.trim()),
    past_purchase_count: Number(values.past_purchase_count.trim()),
    past_return_rate: Number(values.past_return_rate.trim()),
    product_price: Number(values.product_price.trim()),
    discount_percent: Number(values.discount_percent.trim()),
    product_rating: Number(values.product_rating.trim()),
    session_length_minutes: Number(values.session_length_minutes.trim()),
    num_product_views: Number(values.num_product_views.trim()),
    device_type: values.device_type as PredictionRequest["device_type"],
    product_category: values.product_category as PredictionRequest["product_category"],
    shipping_method: values.shipping_method as PredictionRequest["shipping_method"],
    payment_method: values.payment_method as PredictionRequest["payment_method"],
    used_coupon: Number(values.used_coupon) as 0 | 1,
  };

  return { ok: true, data, errors: {} };
}
