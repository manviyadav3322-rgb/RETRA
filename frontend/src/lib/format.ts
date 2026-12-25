import { couponLabel, optionLabel } from "./constants";
import type { PredictionRequest } from "./types";

export function formatScore(score: number): string {
  return `${(score * 100).toFixed(1)}%`;
}

export function formatMetric(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "Not available";
  return value.toFixed(3);
}

export function formatWholePercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export function formatDateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "Unknown time";
  return date.toLocaleString("en-GB", {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function formatDate(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "Unknown date";
  return date.toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
  });
}

/** Short, readable order reference derived from the saved history id. */
export function formatRef(id: string): string {
  const compact = id.replace(/[^a-zA-Z0-9]/g, "").toUpperCase();
  return `RT-${compact.slice(-6).padStart(6, "0")}`;
}

/** Score on the 0–100 road scale (the API score is 0–1). */
export function roadScore(score: number): number {
  return Math.round(Math.max(0, Math.min(1, score)) * 100);
}

export function describeInput(input: PredictionRequest): string {
  return [
    optionLabel("product_category", input.product_category),
    optionLabel("device_type", input.device_type),
    optionLabel("payment_method", input.payment_method),
    `price ${input.product_price}`,
    `age ${input.customer_age}`,
    `coupon ${couponLabel(input.used_coupon)}`,
  ].join(" · ");
}
