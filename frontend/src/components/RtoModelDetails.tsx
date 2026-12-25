"use client";

import { useEffect, useState } from "react";
import {
  ApiError,
  getRtoExperimentalHealth,
  getRtoHealth,
  getRtoModelInfo,
} from "@/lib/api";
import type {
  RtoExperimentalHealthResponse,
  RtoHealthResponse,
  RtoModelInfoResponse,
} from "@/lib/types";

const EXPERIMENTAL_EXPLANATION = [
  "It uses the historical isRTO label from a Bangladesh dataset (June 2019), not completed-RTO data from Indian merchants.",
  "Its score is not a calibrated probability.",
  "It is intended for experimentation and demonstration only, not operational order decisions.",
];

type Loadable<T> =
  | { kind: "loading" }
  | { kind: "ready"; value: T }
  | { kind: "unavailable"; message: string };

function describeHealthFailure(error: unknown): string {
  if (error instanceof ApiError && error.isNetworkError) return error.message;
  return "RTO service status could not be loaded.";
}

function describeModelInfoFailure(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.errorCode === "RTO_DISABLED") {
      return "Model information is unavailable because RTO prediction is disabled.";
    }
    if (error.errorCode === "RTO_MODEL_UNAVAILABLE") {
      return "Model information is unavailable because no approved RTO model is loaded.";
    }
    if (error.isNetworkError) {
      return "Model information could not be loaded because the backend cannot be reached.";
    }
  }
  return "Model information is unavailable.";
}

function describeExperimentalFailure(error: unknown): string {
  if (error instanceof ApiError && error.isNetworkError) return error.message;
  return "Experimental RTO status could not be loaded.";
}

function serviceDisplay(health: RtoHealthResponse): {
  state: "disabled" | "available" | "degraded";
  label: string;
  readiness: string;
} {
  if (health.status === "disabled") {
    return {
      state: "disabled",
      label: "Disabled",
      readiness: "No model loaded (RTO prediction is disabled).",
    };
  }
  if (health.status === "degraded") {
    return {
      state: "degraded",
      label: "Degraded",
      readiness: "Model not ready. No serving model is loaded.",
    };
  }
  return {
    state: "available",
    label: "Available",
    readiness: health.model_loaded
      ? `Model loaded${health.model_version ? `: ${health.model_version}` : ""}.`
      : "Model not ready. No serving model is loaded.",
  };
}

export function RtoModelDetails() {
  const [health, setHealth] = useState<Loadable<RtoHealthResponse>>({ kind: "loading" });
  const [modelInfo, setModelInfo] = useState<Loadable<RtoModelInfoResponse>>({
    kind: "loading",
  });
  const [experimental, setExperimental] =
    useState<Loadable<RtoExperimentalHealthResponse>>({ kind: "loading" });

  useEffect(() => {
    let active = true;
    void Promise.all([
      getRtoHealth()
        .then((value) => ({ ok: true as const, value }))
        .catch((error: unknown) => ({ ok: false as const, error })),
      getRtoModelInfo()
        .then((value) => ({ ok: true as const, value }))
        .catch((error: unknown) => ({ ok: false as const, error })),
      getRtoExperimentalHealth()
        .then((value) => ({ ok: true as const, value }))
        .catch((error: unknown) => ({ ok: false as const, error })),
    ]).then(([healthResult, infoResult, experimentalResult]) => {
      if (!active) return;
      setHealth(
        healthResult.ok
          ? { kind: "ready", value: healthResult.value }
          : { kind: "unavailable", message: describeHealthFailure(healthResult.error) },
      );
      setModelInfo(
        infoResult.ok
          ? { kind: "ready", value: infoResult.value }
          : { kind: "unavailable", message: describeModelInfoFailure(infoResult.error) },
      );
      setExperimental(
        experimentalResult.ok
          ? { kind: "ready", value: experimentalResult.value }
          : {
              kind: "unavailable",
              message: describeExperimentalFailure(experimentalResult.error),
            },
      );
    });
    return () => {
      active = false;
    };
  }, []);

  const service = health.kind === "ready" ? serviceDisplay(health.value) : null;

  return (
    <section
      className="rto-status rto-history-details"
      data-testid="rto-model-details"
      aria-label="RTO model notices"
    >
      <div className="rto-status-head">
        <h3>RTO model notices</h3>
      </div>

      {health.kind === "loading" ? (
        <p role="status">Loading RTO service status…</p>
      ) : health.kind === "unavailable" ? (
        <p data-testid="rto-history-health-unavailable">{health.message}</p>
      ) : (
        <>
          <p>
            <span
              className="rto-badge"
              data-testid="rto-history-service-state"
              data-service-state={service?.state}
            >
              {service?.label}
            </span>
          </p>
          <p data-testid="rto-history-model-readiness">
            <strong>Model readiness:</strong> {service?.readiness}
          </p>
          {health.value.detail ? <p>{health.value.detail}</p> : null}
        </>
      )}

      {modelInfo.kind === "ready" ? (
        <div className="rto-model-info" data-testid="rto-history-model-info">
          <p>
            <strong>Active model:</strong> {modelInfo.value.model_name} ·{" "}
            {modelInfo.value.model_version} · {modelInfo.value.model_status}
          </p>
          <p>
            <strong>Target:</strong> {modelInfo.value.target.name}. <strong>Threshold:</strong>{" "}
            {modelInfo.value.threshold_used}.
          </p>
          <p>{modelInfo.value.score_semantics}</p>
          <p>
            <strong>Features:</strong> {modelInfo.value.feature_list.join(", ")}
          </p>
          {modelInfo.value.limitations.length > 0 ? (
            <ul className="rto-list">
              {modelInfo.value.limitations.map((limitation, index) => (
                <li key={`model-limitation-${index}`}>{limitation}</li>
              ))}
            </ul>
          ) : null}
        </div>
      ) : modelInfo.kind === "unavailable" ? (
        <p data-testid="rto-history-model-info-unavailable">{modelInfo.message}</p>
      ) : (
        <p role="status">Loading model information…</p>
      )}

      {experimental.kind === "ready" ? (
        experimental.value.enabled ? (
          <div
            className="rto-experimental-banner rto-history-experimental"
            data-testid="rto-history-experimental"
            role="note"
          >
            <strong>
              {experimental.value.experimental_notice ||
                "EXPERIMENTAL MODEL — NOT VALIDATED FOR PRODUCTION"}
            </strong>
            <ul className="rto-list">
              {EXPERIMENTAL_EXPLANATION.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
            {experimental.value.status === "ok" && experimental.value.model_loaded ? (
              <p className="rto-meta" data-testid="rto-history-experimental-model-info">
                Experimental model loaded: {experimental.value.model_version} ·{" "}
                {experimental.value.artifact_filename} · SHA-256{" "}
                {experimental.value.artifact_sha256}
              </p>
            ) : (
              <p className="rto-meta" data-testid="rto-history-experimental-unavailable">
                {experimental.value.detail ?? "Experimental model is not loaded."}
              </p>
            )}
          </div>
        ) : (
          <p className="history-note" data-testid="rto-history-experimental-mode">
            Experimental RTO mode: disabled.
          </p>
        )
      ) : experimental.kind === "unavailable" ? (
        <p data-testid="rto-history-experimental-unavailable">{experimental.message}</p>
      ) : (
        <p role="status">Loading experimental RTO status…</p>
      )}
    </section>
  );
}
