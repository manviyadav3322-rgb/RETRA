import { API_BASE_URL } from "./config";
import type {
  FieldErrors,
  HealthResponse,
  ModelInfoResponse,
  PredictionRequest,
  PredictionResponse,
} from "./types";

const REQUEST_TIMEOUT_MS = 12000;

export class ApiError extends Error {
  status: number | null;
  fieldErrors: FieldErrors;
  isNetworkError: boolean;

  constructor(
    message: string,
    options: { status?: number | null; fieldErrors?: FieldErrors; isNetworkError?: boolean } = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.status = options.status ?? null;
    this.fieldErrors = options.fieldErrors ?? {};
    this.isNetworkError = options.isNetworkError ?? false;
  }
}

function parseErrorBody(body: unknown, status: number): {
  message: string;
  fieldErrors: FieldErrors;
} {
  const fieldErrors: FieldErrors = {};

  if (typeof body === "object" && body !== null && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") {
      return { message: detail, fieldErrors };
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
        message: parts.length > 0 ? parts.join(" ") : `Request failed validation (HTTP ${status}).`,
        fieldErrors,
      };
    }
  }

  return { message: `The backend returned HTTP ${status}.`, fieldErrors };
}

async function request<T>(
  path: string,
  init: RequestInit = {},
  baseUrl: string = API_BASE_URL,
): Promise<T> {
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
    const parsed = parseErrorBody(body, response.status);
    throw new ApiError(parsed.message, {
      status: response.status,
      fieldErrors: parsed.fieldErrors,
    });
  }

  if (body === null) {
    throw new ApiError("The backend returned an empty or invalid response.", {
      status: response.status,
    });
  }

  return body as T;
}

export function getHealth(baseUrl: string = API_BASE_URL): Promise<HealthResponse> {
  return request<HealthResponse>("/health", { method: "GET" }, baseUrl);
}

export function getModelInfo(baseUrl: string = API_BASE_URL): Promise<ModelInfoResponse> {
  return request<ModelInfoResponse>("/model-info", { method: "GET" }, baseUrl);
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
    options.baseUrl ?? API_BASE_URL,
  );
}

export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  return "Something went wrong.";
}
