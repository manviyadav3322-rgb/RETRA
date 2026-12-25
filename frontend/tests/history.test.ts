import { describe, expect, it } from "vitest";
import {
  HISTORY_LIMIT,
  HISTORY_STORAGE_KEY,
  addHistoryEntry,
  clearHistory,
  getHistoryEntry,
  getStoredPrediction,
  loadHistory,
  saveHistory,
} from "@/lib/history";
import type { HistoryEntry } from "@/lib/types";
import { PREDICTION_FLAGGED, PREDICTION_NOT_FLAGGED, VALID_ORDER, makeEntry } from "./fixtures";

class MemoryStorage {
  private data = new Map<string, string>();

  getItem(key: string): string | null {
    return this.data.has(key) ? (this.data.get(key) as string) : null;
  }

  setItem(key: string, value: string): void {
    this.data.set(key, value);
  }

  removeItem(key: string): void {
    this.data.delete(key);
  }
}

class FailingStorage extends MemoryStorage {
  setItem(): void {
    throw new Error("QuotaExceededError");
  }
}

describe("prediction history storage", () => {
  it("returns an empty list when nothing is stored or data is corrupt", () => {
    const storage = new MemoryStorage();
    expect(loadHistory(storage)).toEqual([]);
    storage.setItem(HISTORY_STORAGE_KEY, "{not json");
    expect(loadHistory(storage)).toEqual([]);
    storage.setItem(HISTORY_STORAGE_KEY, JSON.stringify({ hello: "world" }));
    expect(loadHistory(storage)).toEqual([]);
    storage.setItem(HISTORY_STORAGE_KEY, JSON.stringify([{ id: 1 }, null, "x"]));
    expect(loadHistory(storage)).toEqual([]);
    expect(loadHistory(null)).toEqual([]);
  });

  it("adds predictions newest first and finds them by id", () => {
    const storage = new MemoryStorage();
    const first = addHistoryEntry(VALID_ORDER, PREDICTION_FLAGGED, storage, null);
    const second = addHistoryEntry(VALID_ORDER, PREDICTION_NOT_FLAGGED, storage, null);

    expect(first.savedLocally).toBe(true);
    expect(second.savedLocally).toBe(true);

    const loaded = loadHistory(storage);
    expect(loaded).toHaveLength(2);
    expect(loaded[0].id).toBe(second.entry.id);
    expect(loaded[1].id).toBe(first.entry.id);
    expect(getHistoryEntry(first.entry.id, storage)?.result).toEqual(PREDICTION_FLAGGED);
    expect(getHistoryEntry("missing-id", storage)).toBeNull();
  });

  it("keeps history after a reload (new read from the same storage)", () => {
    const storage = new MemoryStorage();
    const { entry } = addHistoryEntry(VALID_ORDER, PREDICTION_FLAGGED, storage, null);

    const afterReload = loadHistory(storage);
    expect(afterReload).toEqual([entry]);
    expect(afterReload[0].input).toEqual(VALID_ORDER);
    expect(afterReload[0].result.return_risk_score).toBe(0.616775);
    expect(afterReload[0].createdAt).toBe(entry.createdAt);
  });

  it("clears all saved predictions", () => {
    const storage = new MemoryStorage();
    addHistoryEntry(VALID_ORDER, PREDICTION_FLAGGED, storage, null);
    expect(clearHistory(storage)).toBe(true);
    expect(loadHistory(storage)).toEqual([]);
    expect(storage.getItem(HISTORY_STORAGE_KEY)).toBeNull();
  });

  it("caps stored history at the limit", () => {
    const storage = new MemoryStorage();
    const entries: HistoryEntry[] = Array.from({ length: HISTORY_LIMIT + 5 }, (_, index) =>
      makeEntry(`id-${index}`, PREDICTION_FLAGGED),
    );
    expect(saveHistory(entries, storage)).toBe(true);
    expect(loadHistory(storage)).toHaveLength(HISTORY_LIMIT);
    expect(loadHistory(storage)[0].id).toBe("id-0");
  });

  it("falls back to session storage when localStorage writes fail", () => {
    const failingLocal = new FailingStorage();
    const session = new MemoryStorage();

    const { entry, savedLocally } = addHistoryEntry(
      VALID_ORDER,
      PREDICTION_FLAGGED,
      failingLocal,
      session,
    );

    expect(savedLocally).toBe(false);
    expect(loadHistory(failingLocal)).toEqual([]);
    expect(getStoredPrediction(entry.id, failingLocal, session)).toEqual(entry);
    expect(getStoredPrediction("other-id", failingLocal, session)).toBeNull();
  });
});
