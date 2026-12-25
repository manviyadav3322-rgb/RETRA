import type { RtoFieldErrors, RtoPredictionRequest } from "./types";

export interface RtoSelectOption {
  value: string;
  label: string;
}

/** Canonical v1 vocabularies from `CANONICAL_FEATURE_SPEC.md`. */
export const RTO_ORDER_TYPE_OPTIONS: RtoSelectOption[] = [
  { value: "normal", label: "Normal" },
  { value: "express", label: "Express" },
  { value: "unknown", label: "Unknown" },
];

export const RTO_ORDER_SOURCE_OPTIONS: RtoSelectOption[] = [
  { value: "android", label: "Android" },
  { value: "mobile-site", label: "Mobile site" },
  { value: "desktop", label: "Desktop" },
  { value: "other", label: "Other" },
  { value: "unknown", label: "Unknown" },
];

export interface RtoFormValues {
  order_value: string;
  delivery_charge: string;
  order_type: string;
  order_source: string;
  district: string;
  is_cart_order: boolean;
  order_from_promotional_event: boolean;
}

export const EMPTY_RTO_FORM_VALUES: RtoFormValues = {
  order_value: "",
  delivery_charge: "",
  order_type: "",
  order_source: "",
  district: "",
  is_cart_order: false,
  order_from_promotional_event: false,
};

export type RtoValidationResult =
  | { ok: true; data: RtoPredictionRequest; errors: RtoFieldErrors }
  | { ok: false; data: null; errors: RtoFieldErrors };

const AMOUNT_PATTERN = /^\d+(\.\d{1,2})?$/;
const CONTROL_CHARS = /[\x00-\x1f\x7f]/;

function validateAmount(
  raw: string,
  label: string,
  required: boolean,
  errors: RtoFieldErrors,
  field: "order_value" | "delivery_charge",
): number | undefined {
  const trimmed = raw.trim();
  if (trimmed === "") {
    if (required) errors[field] = `${label} is required.`;
    return undefined;
  }
  if (!AMOUNT_PATTERN.test(trimmed)) {
    errors[field] = `${label} must be 0 or more with at most 2 decimal places.`;
    return undefined;
  }
  const value = Number(trimmed);
  if (!Number.isFinite(value)) {
    errors[field] = `${label} must be a number.`;
    return undefined;
  }
  return value;
}

/**
 * Frontend usability validation for the canonical RTO request.
 * The backend remains authoritative for all validation rules.
 */
export function validateRtoForm(values: RtoFormValues): RtoValidationResult {
  const errors: RtoFieldErrors = {};

  const orderValue = validateAmount(values.order_value, "Order value", true, errors, "order_value");
  const deliveryCharge = validateAmount(
    values.delivery_charge,
    "Delivery charge",
    false,
    errors,
    "delivery_charge",
  );

  if (!values.order_type) {
    errors.order_type = "Order type is required.";
  } else if (!RTO_ORDER_TYPE_OPTIONS.some((option) => option.value === values.order_type)) {
    errors.order_type = "Choose a valid option for order type.";
  }

  if (!values.order_source) {
    errors.order_source = "Order source is required.";
  } else if (!RTO_ORDER_SOURCE_OPTIONS.some((option) => option.value === values.order_source)) {
    errors.order_source = "Choose a valid option for order source.";
  }

  const district = values.district.trim();
  if (district === "") {
    errors.district = "District is required.";
  } else if (CONTROL_CHARS.test(district)) {
    errors.district = "District must not contain control characters.";
  } else if (district.length > 64) {
    errors.district = "District must be at most 64 characters.";
  }

  if (Object.keys(errors).length > 0) {
    return { ok: false, data: null, errors };
  }

  const data: RtoPredictionRequest = {
    order_value: orderValue as number,
    order_type: values.order_type as RtoPredictionRequest["order_type"],
    order_source: values.order_source as RtoPredictionRequest["order_source"],
    district,
    is_cart_order: values.is_cart_order,
    order_from_promotional_event: values.order_from_promotional_event,
    payment_method: "cod",
  };
  if (deliveryCharge !== undefined) {
    data.delivery_charge = deliveryCharge;
  }

  return { ok: true, data, errors: {} };
}
