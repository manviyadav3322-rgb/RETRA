import { describe, expect, it } from "vitest";
import { ALL_FEATURE_NAMES } from "@/lib/constants";
import { EMPTY_FORM_VALUES, validateOrderForm, type FormValues } from "@/lib/validation";
import { VALID_ORDER } from "./fixtures";

const VALID_FORM: FormValues = {
  customer_age: "30",
  past_purchase_count: "8",
  past_return_rate: "0.30",
  product_price: "49.99",
  discount_percent: "20",
  product_rating: "4.2",
  session_length_minutes: "60",
  num_product_views: "12",
  device_type: "mobile",
  product_category: "clothing",
  shipping_method: "express",
  payment_method: "credit_card",
  used_coupon: "1",
};

describe("validateOrderForm", () => {
  it("converts a valid form to the exact 13 backend fields", () => {
    const result = validateOrderForm(VALID_FORM);
    expect(result.ok).toBe(true);
    expect(result.errors).toEqual({});
    expect(result.data).toEqual(VALID_ORDER);
    expect(Object.keys(result.data ?? {}).sort()).toEqual([...ALL_FEATURE_NAMES].sort());
    expect(typeof result.data?.customer_age).toBe("number");
    expect(typeof result.data?.used_coupon).toBe("number");
  });

  it("accepts boundary values", () => {
    const result = validateOrderForm({
      ...VALID_FORM,
      customer_age: "18",
      past_purchase_count: "1",
      past_return_rate: "0",
      product_price: "0",
      discount_percent: "100",
      product_rating: "1",
      session_length_minutes: "0",
      num_product_views: "0",
      used_coupon: "0",
    });
    expect(result.ok).toBe(true);
    const upper = validateOrderForm({
      ...VALID_FORM,
      customer_age: "100",
      past_return_rate: "1",
      product_rating: "5",
    });
    expect(upper.ok).toBe(true);
  });

  it("reports every missing field on an empty form", () => {
    const result = validateOrderForm(EMPTY_FORM_VALUES);
    expect(result.ok).toBe(false);
    expect(Object.keys(result.errors).sort()).toEqual([...ALL_FEATURE_NAMES].sort());
    expect(result.errors.customer_age).toBe("Customer age is required.");
    expect(result.errors.device_type).toBe("Device type is required.");
    expect(result.errors.used_coupon).toBe("Used coupon is required.");
  });

  it.each([
    ["customer_age", "12", "Customer age must be between 18 and 100."],
    ["customer_age", "101", "Customer age must be between 18 and 100."],
    ["customer_age", "30.5", "Customer age must be a whole number."],
    ["customer_age", "thirty", "Customer age must be a whole number."],
    ["past_purchase_count", "0", "Past purchase count must be at least 1."],
    ["past_return_rate", "1.5", "Past return rate must be between 0 and 1."],
    ["past_return_rate", "-0.1", "Past return rate must be between 0 and 1."],
    ["product_price", "-5", "Product price must be at least 0."],
    ["product_price", "cheap", "Product price must be a number."],
    ["discount_percent", "150", "Discount percent must be between 0 and 100."],
    ["product_rating", "0.5", "Product rating must be between 1 and 5."],
    ["product_rating", "6", "Product rating must be between 1 and 5."],
    ["session_length_minutes", "-1", "Session length (minutes) must be at least 0."],
    ["num_product_views", "-1", "Number of product views must be at least 0."],
    ["num_product_views", "2.5", "Number of product views must be a whole number."],
    ["device_type", "watch", "Choose a valid option for device type."],
    ["product_category", "furniture", "Choose a valid option for product category."],
    ["shipping_method", "drone", "Choose a valid option for shipping method."],
    ["payment_method", "cash", "Choose a valid option for payment method."],
    ["used_coupon", "2", "Used coupon must be 0 (no) or 1 (yes)."],
  ] as const)("rejects %s = %s", (field, value, message) => {
    const result = validateOrderForm({ ...VALID_FORM, [field]: value });
    expect(result.ok).toBe(false);
    expect(result.errors[field]).toBe(message);
  });
});
