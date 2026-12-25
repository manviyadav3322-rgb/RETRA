"use client";

import { useState } from "react";
import { OrderForm } from "./OrderForm";
import { RtoPanel } from "./RtoPanel";

type PredictionMode = "product-return" | "rto";

/**
 * The existing /analyse page keeps the product-return prototype form and adds
 * the canonical COD RTO form as a separate mode. Only one form is shown.
 */
export function AnalyseClient() {
  const [mode, setMode] = useState<PredictionMode>("product-return");

  return (
    <>
      <div className="mode-switch" role="group" aria-label="Prediction type">
        <button
          type="button"
          aria-pressed={mode === "product-return"}
          onClick={() => setMode("product-return")}
        >
          Product return
        </button>
        <button type="button" aria-pressed={mode === "rto"} onClick={() => setMode("rto")}>
          COD RTO
        </button>
      </div>
      {mode === "product-return" ? <OrderForm /> : <RtoPanel />}
    </>
  );
}
