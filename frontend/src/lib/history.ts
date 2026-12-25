import type { HistoryEntry, PredictionRequest, PredictionResponse } from "./types";

export const HISTORY_STORAGE_KEY = "rtoshield.prediction-history.v1";
export const HISTORY_CHANGE_EVENT = "rtoshield-history-change";
export const SESSION_FALLBACK_KEY = "rtoshield.last-prediction.v1";
export const HISTORY_LIMIT = 100;

function notifyHistoryChanged(): void {
  if (typeof window === "undefined") return;
  window.dispatchEvent(new Event(HISTORY_CHANGE_EVENT));
}

type StorageLike = Pick<Storage, "getItem" | "setItem" | "removeItem">;

function defaultLocalStorage(): StorageLike | null {
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

function defaultSessionStorage(): StorageLike | null {
  if (typeof window === "undefined") return null;
  try {
    return window.sessionStorage;
  } catch {
    return null;
  }
}

function isHistoryEntry(value: unknown): value is HistoryEntry {
  if (typeof value !== "object" || value === null) return false;
  const entry = value as Partial<HistoryEntry>;
  if (typeof entry.id !== "string" || typeof entry.createdAt !== "string") return false;
  if (typeof entry.input !== "object" || entry.input === null) return false;
  if (typeof entry.result !== "object" || entry.result === null) return false;
  const result = entry.result as Partial<PredictionResponse>;
  return (
    typeof result.return_risk_score === "number" &&
    typeof result.predicted_class === "number" &&
    typeof result.threshold_used === "number"
  );
}

export function createHistoryId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export function loadHistory(storage: StorageLike | null = defaultLocalStorage()): HistoryEntry[] {
  if (!storage) return [];
  try {
    const raw = storage.getItem(HISTORY_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(isHistoryEntry);
  } catch {
    return [];
  }
}

export function saveHistory(
  entries: HistoryEntry[],
  storage: StorageLike | null = defaultLocalStorage(),
): boolean {
  if (!storage) return false;
  try {
    storage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(entries.slice(0, HISTORY_LIMIT)));
    notifyHistoryChanged();
    return true;
  } catch {
    return false;
  }
}

export interface AddHistoryResult {
  entry: HistoryEntry;
  savedLocally: boolean;
}

/**
 * Add one successful prediction to local browser history.
 * If localStorage fails, keep a session fallback so the result page can still show it.
 */
export function addHistoryEntry(
  input: PredictionRequest,
  result: PredictionResponse,
  storage: StorageLike | null = defaultLocalStorage(),
  sessionStorage: StorageLike | null = defaultSessionStorage(),
): AddHistoryResult {
  const entry: HistoryEntry = {
    id: createHistoryId(),
    createdAt: new Date().toISOString(),
    input,
    result,
  };
  const existing = loadHistory(storage);
  const savedLocally = saveHistory([entry, ...existing], storage);
  if (!savedLocally && sessionStorage) {
    try {
      sessionStorage.setItem(SESSION_FALLBACK_KEY, JSON.stringify(entry));
    } catch {
      // Ignore: the result page will show "not found".
    }
  }
  return { entry, savedLocally };
}

export function getHistoryEntry(
  id: string,
  storage: StorageLike | null = defaultLocalStorage(),
): HistoryEntry | null {
  return loadHistory(storage).find((entry) => entry.id === id) ?? null;
}

/** Used by the result page: look in local history first, then the session fallback. */
export function getStoredPrediction(
  id: string,
  storage: StorageLike | null = defaultLocalStorage(),
  sessionStorage: StorageLike | null = defaultSessionStorage(),
): HistoryEntry | null {
  const fromHistory = getHistoryEntry(id, storage);
  if (fromHistory) return fromHistory;
  if (!sessionStorage) return null;
  try {
    const raw = sessionStorage.getItem(SESSION_FALLBACK_KEY);
    if (!raw) return null;
    const parsed: unknown = JSON.parse(raw);
    if (isHistoryEntry(parsed) && parsed.id === id) return parsed;
  } catch {
    // Ignore malformed fallback data.
  }
  return null;
}

export function clearHistory(storage: StorageLike | null = defaultLocalStorage()): boolean {
  if (!storage) return false;
  try {
    storage.removeItem(HISTORY_STORAGE_KEY);
    notifyHistoryChanged();
    return true;
  } catch {
    return false;
  }
}
