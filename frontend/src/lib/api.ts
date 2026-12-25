import { API_BASE_URL } from "./config";
import type {
  FieldErrors,
  HealthResponse,
  ModelInfoResponse,
  PredictionRequest,
  PredictionResponse,
  RtoExperimentalHealthResponse,
  RtoExperimentalPredictionResponse,
  RtoHealthResponse,
  RtoModelInfoResponse,
  RtoPredictionRequest,
  RtoPredictionResponse,
} from "./types";

const REQUEST_TIMEOUT_MS = 12000;

export interface ApiErrorOptions {
  status?: number | null;
  fieldErrors?: FieldErrors;
  isNetworkError?: boolean;
  errorCode?: string | null;
  requestId?: string | null;
}

export class ApiError extends Error {
  status: number | null;
  fieldErrors: FieldErrors;
  isNetworkError: boolean;
  errorCode: string | null;
  requestId: string | null;

  constructor(message: string, options: ApiErrorOptions = {}) {
    super(message);
    this.name = "ApiError";
    this.status = options.status ?? null;
    this.fieldErrors = options.fieldErrors ?? {};
    this.isNetworkError = options.isNetworkError ?? false;
    this.errorCode = options.errorCode ?? null;
    this.requestId = options.requestId ?? null;
  }
}

/** Error from an RTO route. RTO routes use `{detail, error_code, request_id}`. */
export class RtoApiError extends ApiError {
  constructor(message: string, options: ApiErrorOptions = {}) {
    super(message, options);
    this.name = "RtoApiError";
  }
}

interface ParsedError {
  message: string;
  fieldErrors: FieldErrors;
  errorCode: string | null;
  requestId: string | null;
  rto: boolean;
}

interface RequestConfig {
  baseUrl?: string;
  errorMapper?: (body: unknown, status: number) => ParsedError;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseLegacyErrorBody(body: unknown, status: number): ParsedError {
  const fieldErrors: FieldErrors = {};

  if (isRecord(body) && "detail" in body) {
    const detail = body.detail;
    if (typeof detail === "string") {
      return {
        message: detail,
        fieldErrors,
        errorCode: null,
        requestId: null,
        rto: false,
      };
    }
    if (Array.isArray(detail)) {
      const parts: string[] = [];
      for (const item of detail) {
        if (typeof item !== "object" || item === null) continue;
        const record = item as { loc?: unknown; msg?: unknown };
        const loc = Array.isArray(record.loc) ? record.loc : [];
        const message = typeof record.msg === "string" ? record.msg : "Invalid value";
        const last = loc[loc.length - 1];
        if (loc.includes("query")) {
          fieldErrors.threshold = message;
          parts.push(`threshold: ${message}`);
        } else if (typeof last === "string") {
          fieldErrors[last] = message;
          parts.push(`${last}: ${message}`);
        } else {
          parts.push(message);
        }
      }
      return {
        message:
          parts.length > 0
            ? parts.join(" ")
            : `Request failed validation (HTTP ${status}).`,
        fieldErrors,
        errorCode: null,
        requestId: null,
        rto: false,
      };
    }
  }

  return {
    message: `The backend returned HTTP ${status}.`,
    fieldErrors,
    errorCode: null,
    requestId: null,
    rto: false,
  };
}

const RTO_ERROR_MESSAGES: Record<string, string> = {
  RTO_DISABLED: "RTO prediction is disabled. No approved RTO model is configured.",
  RTO_MODEL_UNAVAILABLE: "RTO prediction is unavailable. No approved RTO model is loaded.",
  RTO_EXPERIMENTAL_DISABLED: "Experimental RTO prediction is disabled.",
  RTO_EXPERIMENTAL_MODEL_UNAVAILABLE:
    "Experimental RTO prediction is unavailable. The saved experimental model is not loaded.",
  REQUEST_TOO_LARGE: "The order request is too large.",
  MALFORMED_REQUEST: "The order request could not be read.",
  UNSUPPORTED_MEDIA_TYPE: "The order request format is not supported.",
  INTERNAL_ERROR: "The RTO service could not process this request. Try again later.",
};

function parseRtoErrorBody(body: unknown, status: number): ParsedError {
  const fieldErrors: FieldErrors = {};
  let errorCode: string | null = null;
  let requestId: string | null = null;

  if (isRecord(body)) {
    if (typeof body.error_code === "string") errorCode = body.error_code;
    if (typeof body.request_id === "string") requestId = body.request_id;
    if (Array.isArray(body.detail)) {
      for (const item of body.detail) {
        if (!isRecord(item)) continue;
        const loc = Array.isArray(item.loc) ? item.loc : [];
        const last = loc[loc.length - 1];
        const message = typeof item.msg === "string" ? item.msg : "Invalid value";
        if (typeof last === "string") {
          fieldErrors[last] = message;
        }
      }
    }
  }

  let message: string;
  if (errorCode && RTO_ERROR_MESSAGES[errorCode]) {
    message = RTO_ERROR_MESSAGES[errorCode];
  } else if (status === 422) {
    message =
      errorCode === "UNSUPPORTED_CATEGORY"
        ? "The configured RTO model does not support one of the entered values."
        : "The order details are not valid. Check the fields and try again.";
  } else if (status >= 500) {
    message = "The RTO service could not process this request. Try again later.";
  } else if (status === 404) {
    message = "The RTO service was not found at the configured backend URL.";
  } else {
    message = `The RTO service returned an error (HTTP ${status}).`;
  }

  if (status === 422 && errorCode === "VALIDATION_ERROR") {
    message = "Check the marked fields and try again.";
  }

  return { message, fieldErrors, errorCode, requestId, rto: true };
}

async function request<T>(
  path: string,
  init: RequestInit = {},
  config: RequestConfig = {},
): Promise<T> {
  const baseUrl = config.baseUrl ?? API_BASE_URL;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  let response: Response;
  try {
    response = await fetch(`${baseUrl}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        Accept: "application/json",
        ...(init.body ? { "Content-Type": "application/json" } : {}),
        ...init.headers,
      },
    });
  } catch (error) {
    const aborted =
      error instanceof DOMException
        ? error.name === "AbortError"
        : error instanceof Error && error.name === "AbortError";
    throw new ApiError(
      aborted
        ? `The backend at ${baseUrl} did not respond in time.`
        : `Cannot reach the backend API at ${baseUrl}. Make sure the backend is running.`,
      { isNetworkError: true },
    );
  } finally {
    clearTimeout(timeout);
  }

  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }

  if (!response.ok) {
    const parsed = (config.errorMapper ?? parseLegacyErrorBody)(body, response.status);
    const ErrorClass = parsed.rto ? RtoApiError : ApiError;
    throw new ErrorClass(parsed.message, {
      status: response.status,
      fieldErrors: parsed.fieldErrors,
      errorCode: parsed.errorCode,
      requestId: parsed.requestId,
    });
  }

  if (body === null) {
    throw new ApiError("The backend returned an empty or invalid response.", {
      status: response.status,
    });
  }

  return body as T;
}

function isRtoHealthResponse(value: unknown): value is RtoHealthResponse {
  if (!isRecord(value)) return false;
  return (
    value.service === "retra-rto" &&
    (value.status === "disabled" || value.status === "degraded" || value.status === "ok") &&
    typeof value.model_loaded === "boolean" &&
    (value.model_version === null || typeof value.model_version === "string") &&
    typeof value.contract_version === "string" &&
    (value.model_status === null || typeof value.model_status === "string") &&
    (value.detail === null || typeof value.detail === "string")
  );
}

function isRtoModelInfoResponse(value: unknown): value is RtoModelInfoResponse {
  if (!isRecord(value)) return false;
  const target = value.target;
  return (
    typeof value.model_name === "string" &&
    typeof value.model_version === "string" &&
    typeof value.contract_version === "string" &&
    (value.model_status === "exploratory" ||
      value.model_status === "candidate" ||
      value.model_status === "approved") &&
    isRecord(target) &&
    target.name === "cod_rto" &&
    Array.isArray(value.feature_list) &&
    value.feature_list.every((item) => typeof item === "string") &&
    typeof value.threshold_used === "number" &&
    Number.isFinite(value.threshold_used) &&
    value.threshold_used > 0 &&
    value.threshold_used < 1 &&
    typeof value.score_semantics === "string" &&
    Array.isArray(value.limitations) &&
    value.limitations.every((item) => typeof item === "string")
  );
}

function isRtoExperimentalHealthResponse(
  value: unknown,
): value is RtoExperimentalHealthResponse {
  if (!isRecord(value)) return false;
  return (
    value.service === "retra-rto-experimental" &&
    (value.status === "ok" || value.status === "degraded" || value.status === "disabled") &&
    typeof value.enabled === "boolean" &&
    typeof value.model_loaded === "boolean" &&
    (value.model_version === null || typeof value.model_version === "string") &&
    (value.model_status === null || value.model_status === "exploratory") &&
    (value.artifact_filename === null || typeof value.artifact_filename === "string") &&
    (value.artifact_sha256 === null || typeof value.artifact_sha256 === "string") &&
    typeof value.experimental_notice === "string" &&
    typeof value.training_note === "string" &&
    (value.detail === null || typeof value.detail === "string")
  );
}

function isGenuineExperimentalRtoPrediction(
  value: unknown,
): value is RtoExperimentalPredictionResponse {
  if (!isRecord(value)) return false;
  const score = value.risk_score;
  const warnings = value.warnings;
  const ignoredFields = value.ignored_fields;
  return (
    typeof value.prediction_id === "string" &&
    value.prediction_id.length > 0 &&
    (value.order_id === null || typeof value.order_id === "string") &&
    typeof value.contract_version === "string" &&
    typeof value.model_name === "string" &&
    value.model_name.length > 0 &&
    typeof value.model_version === "string" &&
    value.model_version.length > 0 &&
    value.model_status === "exploratory" &&
    value.experimental === true &&
    value.target === "historical_is_rto" &&
    typeof value.experimental_notice === "string" &&
    typeof value.prediction_timestamp === "string" &&
    typeof score === "number" &&
    Number.isFinite(score) &&
    score >= 0 &&
    score <= 1 &&
    value.score_label === "Experimental historical RTO risk score" &&
    typeof value.score_semantics === "string" &&
    Array.isArray(warnings) &&
    warnings.every(
      (warning) =>
        isRecord(warning) &&
        typeof warning.code === "string" &&
        typeof warning.message === "string",
    ) &&
    Array.isArray(ignoredFields) &&
    ignoredFields.every((item) => typeof item === "string") &&
    Array.isArray(value.limitations) &&
    value.limitations.every((item) => typeof item === "string")
  );
}

function isGenuineRtoPrediction(value: unknown): value is RtoPredictionResponse {
  if (!isRecord(value)) return false;
  const score = value.risk_score;
  const threshold = value.threshold_used;
  const warnings = value.warnings;
  const ignoredFields = value.ignored_fields;
  return (
    typeof value.prediction_id === "string" &&
    value.prediction_id.length > 0 &&
    (value.order_id === null || typeof value.order_id === "string") &&
    typeof value.contract_version === "string" &&
    typeof value.model_name === "string" &&
    value.model_name.length > 0 &&
    typeof value.model_version === "string" &&
    value.model_version.length > 0 &&
    (value.model_status === "exploratory" ||
      value.model_status === "candidate" ||
      value.model_status === "approved") &&
    value.target === "cod_rto" &&
    typeof value.prediction_timestamp === "string" &&
    typeof score === "number" &&
    Number.isFinite(score) &&
    score >= 0 &&
    score <= 1 &&
    typeof threshold === "number" &&
    Number.isFinite(threshold) &&
    threshold > 0 &&
    threshold < 1 &&
    typeof value.flagged_for_review === "boolean" &&
    (value.risk_band === null ||
      value.risk_band === "lower" ||
      value.risk_band === "elevated" ||
      value.risk_band === "higher") &&
    typeof value.score_semantics === "string" &&
    (value.explanation === null || isRecord(value.explanation)) &&
    Array.isArray(warnings) &&
    warnings.every(
      (warning) =>
        isRecord(warning) &&
        typeof warning.code === "string" &&
        typeof warning.message === "string",
    ) &&
    Array.isArray(ignoredFields) &&
    ignoredFields.every((item) => typeof item === "string") &&
    Array.isArray(value.limitations) &&
    value.limitations.every((item) => typeof item === "string")
  );
}

export function getHealth(baseUrl: string = API_BASE_URL): Promise<HealthResponse> {
  return request<HealthResponse>("/health", { method: "GET" }, { baseUrl });
}

export function getModelInfo(baseUrl: string = API_BASE_URL): Promise<ModelInfoResponse> {
  return request<ModelInfoResponse>("/model-info", { method: "GET" }, { baseUrl });
}

export function predictOrder(
  input: PredictionRequest,
  options: { threshold?: number; baseUrl?: string } = {},
): Promise<PredictionResponse> {
  const params = new URLSearchParams();
  if (options.threshold !== undefined) {
    params.set("threshold", String(options.threshold));
  }
  const query = params.toString();
  const path = query ? `/predict?${query}` : "/predict";
  return request<PredictionResponse>(
    path,
    { method: "POST", body: JSON.stringify(input) },
    { baseUrl: options.baseUrl ?? API_BASE_URL },
  );
}

export async function getRtoHealth(baseUrl: string = API_BASE_URL): Promise<RtoHealthResponse> {
  const health = await request<RtoHealthResponse>(
    "/rto/health",
    { method: "GET" },
    { baseUrl, errorMapper: parseRtoErrorBody },
  );
  if (!isRtoHealthResponse(health)) {
    throw new ApiError("The RTO service returned an invalid health response.", { status: 200 });
  }
  return health;
}

export async function getRtoModelInfo(
  baseUrl: string = API_BASE_URL,
): Promise<RtoModelInfoResponse> {
  const info = await request<RtoModelInfoResponse>(
    "/rto/model-info",
    { method: "GET" },
    { baseUrl, errorMapper: parseRtoErrorBody },
  );
  if (!isRtoModelInfoResponse(info)) {
    throw new RtoApiError("The RTO service returned invalid model information.", {
      status: 200,
      errorCode: "INVALID_RESPONSE",
    });
  }
  return info;
}

export async function predictRto(
  input: RtoPredictionRequest,
  options: { baseUrl?: string } = {},
): Promise<RtoPredictionResponse> {
  const result = await request<RtoPredictionResponse>(
    "/predict/rto",
    { method: "POST", body: JSON.stringify(input) },
    { baseUrl: options.baseUrl ?? API_BASE_URL, errorMapper: parseRtoErrorBody },
  );
  if (!isGenuineRtoPrediction(result)) {
    throw new RtoApiError("The RTO service returned an invalid prediction response.", {
      status: 200,
      errorCode: "INVALID_RESPONSE",
    });
  }
  return result;
}

export async function getRtoExperimentalHealth(
  baseUrl: string = API_BASE_URL,
): Promise<RtoExperimentalHealthResponse> {
  const health = await request<RtoExperimentalHealthResponse>(
    "/rto/experimental/health",
    { method: "GET" },
    { baseUrl, errorMapper: parseRtoErrorBody },
  );
  if (!isRtoExperimentalHealthResponse(health)) {
    throw new RtoApiError("The RTO service returned an invalid experimental health response.", {
      status: 200,
      errorCode: "INVALID_RESPONSE",
    });
  }
  return health;
}

export async function predictRtoExperimental(
  input: RtoPredictionRequest,
  options: { baseUrl?: string } = {},
): Promise<RtoExperimentalPredictionResponse> {
  const result = await request<RtoExperimentalPredictionResponse>(
    "/predict/rto/experimental",
    { method: "POST", body: JSON.stringify(input) },
    { baseUrl: options.baseUrl ?? API_BASE_URL, errorMapper: parseRtoErrorBody },
  );
  if (!isGenuineExperimentalRtoPrediction(result)) {
    throw new RtoApiError("The RTO service returned an invalid experimental prediction response.", {
      status: 200,
      errorCode: "INVALID_RESPONSE",
    });
  }
  return result;
}

export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  return "Something went wrong.";
}
