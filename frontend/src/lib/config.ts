const rawBaseUrl =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

/** Base URL of the FastAPI backend, without a trailing slash. */
export const API_BASE_URL = rawBaseUrl.replace(/\/+$/, "");
