import { describe, expect, it } from "vitest";
import { EMPTY_RTO_FORM_VALUES, validateRtoForm, type RtoFormValues } from "@/lib/rto";
import { RTO_ORDER } from "./rto-fixtures";

const VALID_FORM: RtoFormValues = {
  order_value: "1299",
  delivery_charge: "65",
  order_type: "normal",
  order_source: "mobile-site",
  district: "  Pune  ",
  is_cart_order: true,
  order_from_promotional_event: false,
};

describe("validateRtoForm", () => {
  it("builds the exact canonical RTO request fields", () => {
    const result = validateRtoForm(VALID_FORM);

    expect(result.ok).toBe(true);
    expect(result.errors).toEqual({});
    expect(result.data).toEqual(RTO_ORDER);
    expect(Object.keys(result.data ?? {}).sort()).toEqual([
      "delivery_charge",
      "district",
      "is_cart_order",
      "order_from_promotional_event",
      "order_source",
      "order_type",
      "order_value",
      "payment_method",
    ]);
    expect(result.data?.payment_method).toBe("cod");
  });

  it("omits delivery_charge when the optional field is left blank", () => {
    const result = validateRtoForm({ ...VALID_FORM, delivery_charge: "   " });

    expect(result.ok).toBe(true);
    expect(result.data).not.toHaveProperty("delivery_charge");
  });

  it("accepts zero amounts and boundary districts", () => {
    expect(validateRtoForm({ ...VALID_FORM, order_value: "0", delivery_charge: "0" }).ok).toBe(
      true,
    );
    expect(validateRtoForm({ ...VALID_FORM, district: "unknown" }).ok).toBe(true);
    expect(validateRtoForm({ ...VALID_FORM, district: "D".repeat(64) }).ok).toBe(true);
  });

  it("reports every required field on an empty form", () => {
    const result = validateRtoForm(EMPTY_RTO_FORM_VALUES);

    expect(result.ok).toBe(false);
    expect(result.errors.order_value).toBe("Order value is required.");
    expect(result.errors.order_type).toBe("Order type is required.");
    expect(result.errors.order_source).toBe("Order source is required.");
    expect(result.errors.district).toBe("District is required.");
  });

  it.each([
    ["order_value", "-1", "Order value must be 0 or more with at most 2 decimal places."],
    ["order_value", "12.345", "Order value must be 0 or more with at most 2 decimal places."],
    ["order_value", "free", "Order value must be 0 or more with at most 2 decimal places."],
    ["delivery_charge", "-5", "Delivery charge must be 0 or more with at most 2 decimal places."],
    ["delivery_charge", "1.999", "Delivery charge must be 0 or more with at most 2 decimal places."],
    ["order_type", "standard", "Choose a valid option for order type."],
    ["order_source", "ios", "Choose a valid option for order source."],
    ["district", "D".repeat(65), "District must be at most 64 characters."],
  ] as const)("rejects %s = %s", (field, value, message) => {
    const result = validateRtoForm({ ...VALID_FORM, [field]: value });
    expect(result.ok).toBe(false);
    expect(result.errors[field]).toBe(message);
  });
});
