const DEFAULT_API_BASE_URL = "http://localhost:8000";

/** Trim a configured API base URL and remove trailing slashes. */
export function normalizeApiBaseUrl(raw: string | undefined): string {
  const value = raw?.trim();
  return (value ? value : DEFAULT_API_BASE_URL).replace(/\/+$/, "");
}

/** Base URL of the FastAPI backend, without a trailing slash. */
export const API_BASE_URL = normalizeApiBaseUrl(process.env.NEXT_PUBLIC_API_BASE_URL);
