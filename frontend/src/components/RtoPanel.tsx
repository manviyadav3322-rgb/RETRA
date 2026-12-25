"use client";

import { useEffect, useState, type FormEvent } from "react";
import {
  ApiError,
  getRtoExperimentalHealth,
  predictRto,
  predictRtoExperimental,
} from "@/lib/api";
import {
  EMPTY_RTO_FORM_VALUES,
  RTO_ORDER_SOURCE_OPTIONS,
  RTO_ORDER_TYPE_OPTIONS,
  validateRtoForm,
  type RtoFormValues,
} from "@/lib/rto";
import type {
  RtoExperimentalHealthResponse,
  RtoExperimentalPredictionResponse,
  RtoFieldErrors,
  RtoPredictionResponse,
} from "@/lib/types";
import { Dropdown } from "./Dropdown";
import { TripOverlay } from "./TripOverlay";

type ExperimentalState =
  | { kind: "checking" }
  | { kind: "ready"; health: RtoExperimentalHealthResponse }
  | { kind: "unavailable"; message: string };

type RequestState =
  | { kind: "idle" }
  | { kind: "validating" }
  | { kind: "loading" }
  | { kind: "disabled"; message: string; requestId: string | null }
  | { kind: "model_unavailable"; message: string; requestId: string | null }
  | { kind: "experimental_disabled"; message: string; requestId: string | null }
  | {
      kind: "experimental_model_unavailable";
      message: string;
      requestId: string | null;
    }
  | { kind: "validation_error"; message: string; requestId?: string | null }
  | { kind: "network_error"; message: string }
  | { kind: "error"; message: string; requestId: string | null }
  | { kind: "success"; prediction: RtoPredictionResponse }
  | { kind: "experimental_success"; prediction: RtoExperimentalPredictionResponse };

function describeExperimentalFailure(error: unknown): string {
  if (error instanceof ApiError && error.isNetworkError) return error.message;
  return "Experimental RTO status could not be loaded.";
}

function stateTitle(
  kind: Exclude<
    RequestState["kind"],
    "idle" | "validating" | "loading" | "success" | "experimental_success"
  >,
): string {
  switch (kind) {
    case "disabled":
      return "Disabled.";
    case "model_unavailable":
      return "Model unavailable.";
    case "experimental_disabled":
      return "Experimental mode disabled.";
    case "experimental_model_unavailable":
      return "Experimental model unavailable.";
    case "validation_error":
      return "Validation error.";
    case "network_error":
      return "Network error.";
    case "error":
      return "Request failed.";
  }
}

function RtoResult({ prediction }: { prediction: RtoPredictionResponse }) {
  return (
    <section
      className={`rto-result${prediction.flagged_for_review ? " hi" : ""}`}
      data-testid="rto-result"
      aria-label="RTO prediction result"
    >
      <div className="rto-result-header">
        <h3>RTO prediction</h3>
        <span className={`tag${prediction.flagged_for_review ? " hi" : ""}`}>
          {prediction.flagged_for_review ? "Flagged for review" : "Not flagged for review"}
        </span>
      </div>
      <p className="rto-score">
        Risk score{" "}
        <strong data-testid="rto-risk-score">{prediction.risk_score.toFixed(3)}</strong>{" "}
        <span>on a 0 to 1 scale. Not a probability.</span>
      </p>
      <p className="history-note">{prediction.score_semantics}</p>
      <div className="rto-meta">
        <span>
          Model: {prediction.model_name} ({prediction.model_version}, {prediction.model_status})
        </span>
        <span>Contract: {prediction.contract_version}</span>
        <span>Target: {prediction.target}</span>
        <span>Threshold used: {prediction.threshold_used}</span>
        <span>Prediction ID: {prediction.prediction_id}</span>
      </div>
      {prediction.warnings.length > 0 ? (
        <div>
          <p className="rto-meta-label">Data notes</p>
          <ul className="rto-list">
            {prediction.warnings.map((warning, index) => (
              <li key={`${warning.code}-${index}`}>{warning.message}</li>
            ))}
          </ul>
        </div>
      ) : null}
      {prediction.limitations.length > 0 ? (
        <div>
          <p className="rto-meta-label">Limitations</p>
          <ul className="rto-list">
            {prediction.limitations.map((limitation, index) => (
              <li key={`limitation-${index}`}>{limitation}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  );
}

function RtoExperimentalResult({
  prediction,
}: {
  prediction: RtoExperimentalPredictionResponse;
}) {
  return (
    <section
      className="rto-result rto-experimental-result"
      data-testid="rto-experimental-result"
      aria-label="Experimental RTO prediction result"
    >
      <div className="rto-result-header">
        <h3>Experimental historical RTO risk score</h3>
      </div>
      <p className="rto-experimental-warning" data-testid="rto-result-notice">
        {prediction.experimental_notice}
      </p>
      <p className="rto-score">
        {prediction.score_label}{" "}
        <strong data-testid="rto-experimental-risk-score">
          {prediction.risk_score.toFixed(3)}
        </strong>{" "}
        <span>on a 0 to 1 scale. Not a calibrated probability.</span>
      </p>
      <p className="history-note">{prediction.score_semantics}</p>
      <div className="rto-meta">
        <span>
          Model: {prediction.model_name} ({prediction.model_version}, {prediction.model_status})
        </span>
        <span>Contract: {prediction.contract_version}</span>
        <span>Target label: {prediction.target} (historical isRTO)</span>
        <span>Prediction ID: {prediction.prediction_id}</span>
      </div>
      {prediction.warnings.length > 0 ? (
        <div>
          <p className="rto-meta-label">Data notes</p>
          <ul className="rto-list">
            {prediction.warnings.map((warning, index) => (
              <li key={`${warning.code}-${index}`}>{warning.message}</li>
            ))}
          </ul>
        </div>
      ) : null}
      {prediction.limitations.length > 0 ? (
        <div>
          <p className="rto-meta-label">Limitations</p>
          <ul className="rto-list">
            {prediction.limitations.map((limitation, index) => (
              <li key={`experimental-limitation-${index}`}>{limitation}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  );
}

export function RtoPanel() {
  const [experimental, setExperimental] = useState<ExperimentalState>({
    kind: "checking",
  });
  const [values, setValues] = useState<RtoFormValues>({ ...EMPTY_RTO_FORM_VALUES });
  const [errors, setErrors] = useState<RtoFieldErrors>({});
  const [phase, setPhase] = useState<RequestState>({ kind: "idle" });

  useEffect(() => {
    let active = true;
    void getRtoExperimentalHealth()
      .then((value) => {
        if (active) setExperimental({ kind: "ready", health: value });
      })
      .catch((error: unknown) => {
        if (active) {
          setExperimental({ kind: "unavailable", message: describeExperimentalFailure(error) });
        }
      });
    return () => {
      active = false;
    };
  }, []);

  const busy = phase.kind === "validating" || phase.kind === "loading";
  const experimentalHealth =
    experimental.kind === "ready" ? experimental.health : null;
  const experimentalEnabled = experimentalHealth?.enabled === true;

  function setValue<K extends keyof RtoFormValues>(name: K, value: RtoFormValues[K]) {
    setValues((previous) => ({ ...previous, [name]: value }));
    setErrors((previous) => {
      if (!previous[name]) return previous;
      const next = { ...previous };
      delete next[name];
      return next;
    });
    setPhase((previous) =>
      previous.kind === "validating" || previous.kind === "loading" ? previous : { kind: "idle" },
    );
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    setErrors({});
    setPhase({ kind: "validating" });
    await new Promise<void>((resolve) => setTimeout(resolve, 0));

    const validation = validateRtoForm(values);
    if (!validation.ok) {
      setErrors(validation.errors);
      setPhase({ kind: "validation_error", message: "Check the marked fields and try again." });
      return;
    }

    setPhase({ kind: "loading" });
    try {
      if (experimentalEnabled) {
        const prediction = await predictRtoExperimental(validation.data);
        setPhase({ kind: "experimental_success", prediction });
      } else {
        const prediction = await predictRto(validation.data);
        setPhase({ kind: "success", prediction });
      }
    } catch (error) {
      if (error instanceof ApiError) {
        if (error.errorCode === "RTO_DISABLED") {
          setPhase({ kind: "disabled", message: error.message, requestId: error.requestId });
          return;
        }
        if (error.errorCode === "RTO_MODEL_UNAVAILABLE") {
          setPhase({
            kind: "model_unavailable",
            message: error.message,
            requestId: error.requestId,
          });
          return;
        }
        if (error.errorCode === "RTO_EXPERIMENTAL_DISABLED") {
          setPhase({
            kind: "experimental_disabled",
            message: error.message,
            requestId: error.requestId,
          });
          return;
        }
        if (error.errorCode === "RTO_EXPERIMENTAL_MODEL_UNAVAILABLE") {
          setPhase({
            kind: "experimental_model_unavailable",
            message: error.message,
            requestId: error.requestId,
          });
          return;
        }
        if (error.status === 422) {
          setErrors(error.fieldErrors as RtoFieldErrors);
          setPhase({
            kind: "validation_error",
            message: error.message,
            requestId: error.requestId,
          });
          return;
        }
        if (error.isNetworkError) {
          setPhase({ kind: "network_error", message: error.message });
          return;
        }
        setPhase({ kind: "error", message: error.message, requestId: error.requestId });
        return;
      }
      setPhase({ kind: "error", message: "The RTO request could not be completed.", requestId: null });
    }
  }

  const errorNotice =
    phase.kind === "disabled" ||
    phase.kind === "model_unavailable" ||
    phase.kind === "experimental_disabled" ||
    phase.kind === "experimental_model_unavailable" ||
    phase.kind === "validation_error" ||
    phase.kind === "network_error" ||
    phase.kind === "error"
      ? phase
      : null;

  return (
    <>
      {phase.kind === "loading" ? <TripOverlay /> : null}

      <form
        onSubmit={handleSubmit}
        noValidate
        aria-label="Analyse a COD order"
        aria-busy={busy || undefined}
      >
        <h2>Analyse a COD order</h2>
        <p className="history-note">
          {experimentalEnabled
            ? "Experimental historical RTO scoring. Full model notices and details are in History."
            : "COD Return-to-Origin risk at order placement. No approved RTO model exists yet. This form shows a score only when the backend returns a genuine prediction."}
        </p>

        {phase.kind === "validating" ? (
          <p className="history-note" data-state="validating" role="status">
            Validating order details…
          </p>
        ) : null}
        {phase.kind === "loading" ? (
          <p className="history-note" data-state="loading" role="status">
            Submitting the order to the RTO service…
          </p>
        ) : null}
        {errorNotice ? (
          <div className="rto-notice" data-state={errorNotice.kind} role="alert">
            <strong>{stateTitle(errorNotice.kind)}</strong>{" "}
            <span>{errorNotice.message}</span>
            {"requestId" in errorNotice && errorNotice.requestId ? (
              <span className="rto-request-id">Request reference: {errorNotice.requestId}</span>
            ) : null}
          </div>
        ) : null}

        <fieldset disabled={busy}>
          <legend>Order details</legend>
          <label>
            Order value
            <input
              name="order_value"
              type="number"
              inputMode="decimal"
              min={0}
              step={0.01}
              required
              value={values.order_value}
              onChange={(event) => setValue("order_value", event.target.value)}
              aria-invalid={errors.order_value ? true : undefined}
              aria-describedby={errors.order_value ? "rto-order_value-error" : undefined}
            />
            {errors.order_value ? (
              <span className="field-error" id="rto-order_value-error">
                {errors.order_value}
              </span>
            ) : null}
          </label>
          <label>
            Delivery charge (optional)
            <input
              name="delivery_charge"
              type="number"
              inputMode="decimal"
              min={0}
              step={0.01}
              value={values.delivery_charge}
              onChange={(event) => setValue("delivery_charge", event.target.value)}
              aria-invalid={errors.delivery_charge ? true : undefined}
              aria-describedby={errors.delivery_charge ? "rto-delivery_charge-error" : undefined}
            />
            {errors.delivery_charge ? (
              <span className="field-error" id="rto-delivery_charge-error">
                {errors.delivery_charge}
              </span>
            ) : null}
          </label>
          <label>
            District
            <input
              name="district"
              type="text"
              autoComplete="off"
              required
              placeholder="District name or unknown"
              value={values.district}
              onChange={(event) => setValue("district", event.target.value)}
              aria-invalid={errors.district ? true : undefined}
              aria-describedby={errors.district ? "rto-district-error" : undefined}
            />
            {errors.district ? (
              <span className="field-error" id="rto-district-error">
                {errors.district}
              </span>
            ) : null}
          </label>
        </fieldset>

        <fieldset disabled={busy}>
          <legend>Order context</legend>
          <Dropdown
            id="rto-order-type"
            label="Order type"
            value={values.order_type}
            options={RTO_ORDER_TYPE_OPTIONS}
            onChange={(next) => setValue("order_type", next)}
            error={errors.order_type}
          />
          <Dropdown
            id="rto-order-source"
            label="Order source"
            value={values.order_source}
            options={RTO_ORDER_SOURCE_OPTIONS}
            onChange={(next) => setValue("order_source", next)}
            error={errors.order_source}
          />
          <label>
            Payment method
            <input
              name="payment_method_display"
              type="text"
              value="Cash on delivery (COD)"
              readOnly
              aria-readonly="true"
            />
            <span className="rto-hint">Only COD orders are in scope for RTO prediction.</span>
          </label>
        </fieldset>

        <fieldset disabled={busy}>
          <legend>Order flags</legend>
          <label>
            Cart order
            <input
              type="checkbox"
              name="is_cart_order"
              checked={values.is_cart_order}
              onChange={(event) => setValue("is_cart_order", event.target.checked)}
            />
            <span className="rto-hint">Order contains items added from a cart.</span>
          </label>
          <label>
            Promotional event order
            <input
              type="checkbox"
              name="order_from_promotional_event"
              checked={values.order_from_promotional_event}
              onChange={(event) =>
                setValue("order_from_promotional_event", event.target.checked)
              }
            />
            <span className="rto-hint">Order was placed during a promotional event.</span>
          </label>
        </fieldset>

        <div className="actions">
          <button type="submit" className={`send${busy ? " go" : ""}`} disabled={busy}>
            {phase.kind === "validating"
              ? "Validating…"
              : phase.kind === "loading"
                ? "Submitting…"
                : "Submit RTO order"}
          </button>
        </div>
      </form>

      {phase.kind === "success" ? <RtoResult prediction={phase.prediction} /> : null}
      {phase.kind === "experimental_success" ? (
        <RtoExperimentalResult prediction={phase.prediction} />
      ) : null}
    </>
  );
}
