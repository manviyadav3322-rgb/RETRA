"use client";

import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";
import { ApiError, errorMessage, predictOrder } from "@/lib/api";
import { CATEGORY_FIELDS, NUMERIC_FIELDS } from "@/lib/constants";
import { addHistoryEntry } from "@/lib/history";
import type { FieldErrors } from "@/lib/types";
import { EMPTY_FORM_VALUES, validateOrderForm, type FormValues } from "@/lib/validation";
import { TripOverlay } from "./TripOverlay";
import { Dropdown } from "./Dropdown";

const MIN_TRIP_MS = 1600;

/** Form labels and units for the landing prototype look. Ranges, steps and
 * options come from the backend schema mirror in shared (constants/validation). */
const NUMERIC_LABELS: Record<string, string> = {
  customer_age: "Age",
  past_purchase_count: "Past purchases",
  past_return_rate: "Past return rate (%)",
  product_price: "Price",
  discount_percent: "Discount (%)",
  product_rating: "Rating (1 to 5)",
  session_length_minutes: "Session length (minutes)",
  num_product_views: "Products viewed",
};

const GROUPS: { title: string; numeric: string[]; categories: string[]; coupon?: boolean }[] = [
  {
    title: "Customer profile",
    numeric: ["customer_age", "past_purchase_count", "past_return_rate"],
    categories: [],
  },
  {
    title: "Product details",
    numeric: ["product_price", "discount_percent", "product_rating"],
    categories: ["product_category"],
  },
  {
    title: "Shopping behaviour",
    numeric: ["session_length_minutes", "num_product_views"],
    categories: ["device_type"],
    coupon: true,
  },
  {
    title: "Order fulfilment",
    numeric: [],
    categories: ["shipping_method", "payment_method"],
  },
];

const INITIAL_VALUES: FormValues = { ...EMPTY_FORM_VALUES, used_coupon: "0" };

function wait(ms: number) {
  return new Promise<void>((resolve) => setTimeout(resolve, ms));
}

export function OrderForm() {
  const router = useRouter();
  const [values, setValues] = useState<FormValues>(INITIAL_VALUES);
  const [errors, setErrors] = useState<FieldErrors>({});
  const [formError, setFormError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  function setValue(name: keyof FormValues, value: string) {
    setValues((previous) => ({ ...previous, [name]: value }));
    setErrors((previous) => {
      if (!previous[name]) return previous;
      const next = { ...previous };
      delete next[name];
      return next;
    });
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (submitting) return;
    setFormError("");

    // The form shows the return rate as a percent (0–100). The API takes a share (0–1).
    const rateRaw = values.past_return_rate.trim();
    const rateNumber = Number(rateRaw);
    const rateForApi =
      rateRaw !== "" && Number.isFinite(rateNumber)
        ? String(Number((rateNumber / 100).toFixed(6)))
        : rateRaw;
    const toValidate: FormValues = { ...values, past_return_rate: rateForApi };

    const validation = validateOrderForm(toValidate);
    if (!validation.ok) {
      setErrors(validation.errors);
      setFormError("Check the marked fields and try again.");
      return;
    }

    setErrors({});
    setSubmitting(true);
    try {
      const [prediction] = await Promise.all([
        predictOrder(validation.data),
        wait(MIN_TRIP_MS),
      ]);
      const { entry } = addHistoryEntry(validation.data, prediction);
      router.push(`/result/${encodeURIComponent(entry.id)}`);
    } catch (error) {
      if (error instanceof ApiError) {
        setErrors(error.fieldErrors);
        setFormError(error.message);
      } else {
        setFormError(errorMessage(error));
      }
      setSubmitting(false);
    }
  }

  function renderNumeric(name: string) {
    const field = NUMERIC_FIELDS.find((item) => item.name === name);
    if (!field) return null;
    const isRate = field.name === "past_return_rate";
    const error = errors[field.name];
    const min = field.min;
    const max = isRate ? 100 : field.max;
    const step = isRate ? 0.1 : field.step;
    return (
      <label key={field.name}>
        {NUMERIC_LABELS[field.name]}
        <input
          name={field.name}
          type="number"
          inputMode={field.kind === "integer" ? "numeric" : "decimal"}
          min={min}
          max={max}
          step={step}
          required
          value={values[field.name]}
          onChange={(event) => setValue(field.name, event.target.value)}
          aria-invalid={error ? true : undefined}
          aria-describedby={error ? `${field.name}-error` : undefined}
        />
        {error ? (
          <span className="field-error" id={`${field.name}-error`}>
            {error}
          </span>
        ) : null}
      </label>
    );
  }

  function renderCategory(name: string) {
    const field = CATEGORY_FIELDS.find((item) => item.name === name);
    if (!field) return null;
    const error = errors[field.name];
    const id = `${field.name}-select`;
    return (
      <Dropdown
        key={field.name}
        id={id}
        label={field.label}
        value={values[field.name]}
        options={field.options}
        onChange={(next) => setValue(field.name, next)}
        error={error}
      />
    );
  }

  const couponError = errors.used_coupon;

  return (
    <>
      {submitting ? <TripOverlay /> : null}
      <form onSubmit={handleSubmit} noValidate aria-label="Analyse an order">
        <h2>Analyse an order</h2>
        {formError ? (
          <p id="err" className="form-error" role="alert">
            {formError}
          </p>
        ) : null}
        {GROUPS.map((group) => (
          <fieldset key={group.title}>
            <legend>{group.title}</legend>
            {group.numeric.map(renderNumeric)}
            {group.categories.map(renderCategory)}
            {group.coupon ? (
              <label>
                Used a coupon
                <input
                  type="checkbox"
                  name="used_coupon"
                  checked={values.used_coupon === "1"}
                  onChange={(event) => setValue("used_coupon", event.target.checked ? "1" : "0")}
                  aria-invalid={couponError ? true : undefined}
                  aria-describedby={couponError ? "used_coupon-error" : undefined}
                />
                {couponError ? (
                  <span className="field-error" id="used_coupon-error">
                    {couponError}
                  </span>
                ) : null}
              </label>
            ) : null}
          </fieldset>
        ))}
        <div className="actions">
          <button type="submit" className={`send${submitting ? " go" : ""}`} disabled={submitting}>
            {submitting ? "Analysing…" : "Analyse"}
          </button>
        </div>
      </form>
    </>
  );
}
