"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { RouteTrack } from "@/components/RouteTrack";
import { SiteNav } from "@/components/SiteNav";
import { useStoredPrediction } from "@/hooks/useStoredPrediction";
import { ALL_FEATURE_NAMES, CATEGORY_FIELDS, FIELD_LABELS, optionLabel } from "@/lib/constants";
import { formatDate, formatRef, roadScore } from "@/lib/format";
import type { PredictionRequest } from "@/lib/types";

const GROUPS: { title: string; fields: (keyof PredictionRequest)[] }[] = [
  {
    title: "Customer profile",
    fields: ["customer_age", "past_purchase_count", "past_return_rate"],
  },
  {
    title: "Product details",
    fields: ["product_price", "discount_percent", "product_rating", "product_category"],
  },
  {
    title: "Shopping behaviour",
    fields: ["session_length_minutes", "num_product_views", "device_type", "used_coupon"],
  },
  {
    title: "Order fulfilment",
    fields: ["shipping_method", "payment_method"],
  },
];

const CATEGORY_KEYS: (keyof PredictionRequest)[] = CATEGORY_FIELDS.map((field) => field.name);

function showValue(key: keyof PredictionRequest, input: PredictionRequest): string {
  if (CATEGORY_KEYS.includes(key)) {
    return optionLabel(
      key as "device_type" | "product_category" | "shipping_method" | "payment_method",
      String(input[key]),
    );
  }
  switch (key) {
    case "used_coupon":
      return input.used_coupon === 1 ? "Yes" : "No";
    case "past_return_rate":
      return `${Number((input.past_return_rate * 100).toFixed(1))}%`;
    case "discount_percent":
      return `${input.discount_percent}%`;
    default:
      return String(input[key]);
  }
}

function summaryLabel(key: keyof PredictionRequest): string {
  return FIELD_LABELS[key];
}

export function ResultClient() {
  const params = useParams();
  const rawRef = params?.ref;
  const ref = Array.isArray(rawRef) ? rawRef[0] : (rawRef ?? "");
  let decoded = ref;
  try {
    decoded = decodeURIComponent(ref);
  } catch {
    decoded = ref;
  }
  const entry = useStoredPrediction(decoded);

  if (entry === undefined) {
    return (
      <section className="app">
        <SiteNav />
        <p className="history-note">Loading prediction…</p>
      </section>
    );
  }

  if (entry === null) {
    return (
      <section className="app">
        <SiteNav />
        <h2>Result not found</h2>
        <p className="history-note">
          This prediction is not saved in this browser. It may have been cleared, or the link
          may be wrong.
        </p>
        <div className="actions">
          <Link className="act" href="/history">
            Open history
          </Link>
          <Link href="/analyse">Analyse an order</Link>
        </div>
      </section>
    );
  }

  const { result, input } = entry;
  const score = roadScore(result.return_risk_score);
  const flagged = result.predicted_class === 1;
  const outcome = flagged ? "Likely return" : "Likely kept";
  const hi = flagged ? " hi" : "";
  const refLabel = formatRef(entry.id);

  return (
    <section className="app">
      <SiteNav />
      <div className={`hero${hi}`}>
        <div className="score" aria-label={`Experimental return-risk score ${score} out of 100`}>
          {score}
        </div>
        <div>
          <span className={`tag${hi}`}>{outcome}</span>
          <span>
            Experimental return-risk score out of 100. It is not a verified probability.
          </span>
          <b>
            Predicts customer product returns, not COD RTO.
          </b>
        </div>
      </div>

      <RouteTrack score={score} />

      <p className="history-note" style={{ marginTop: 28, marginBottom: 0 }}>
        Order {refLabel}, {formatDate(entry.createdAt)}
      </p>

      <div className="groups">
        {GROUPS.map((group) => (
          <div key={group.title}>
            <h3>{group.title}</h3>
            <dl>
              {group.fields.map((key) => (
                <div key={key}>
                  <dt>{summaryLabel(key)}</dt>
                  <dd>{showValue(key, input)}</dd>
                </div>
              ))}
            </dl>
          </div>
        ))}
      </div>

      <details style={{ marginBottom: 28 }}>
        <summary style={{ cursor: "pointer", fontSize: "0.8rem", color: "#999" }}>
          All 13 inputs
        </summary>
        <dl>
          {ALL_FEATURE_NAMES.map((name) => (
            <div key={name}>
              <dt>{FIELD_LABELS[name]}</dt>
              <dd>{showValue(name, input)}</dd>
            </div>
          ))}
        </dl>
      </details>

      <div className="actions">
        <Link className="act" href="/analyse">
          Analyse another order
        </Link>
        <Link href="/history">View history</Link>
      </div>
    </section>
  );
}
