"use client";

import { useSyncExternalStore } from "react";
import { HISTORY_CHANGE_EVENT, HISTORY_STORAGE_KEY, getStoredPrediction } from "@/lib/history";
import type { HistoryEntry } from "@/lib/types";

let cachedKey: string | undefined;
let cachedEntry: HistoryEntry | null = null;

function subscribe(onChange: () => void): () => void {
  window.addEventListener("storage", onChange);
  window.addEventListener(HISTORY_CHANGE_EVENT, onChange);
  return () => {
    window.removeEventListener("storage", onChange);
    window.removeEventListener(HISTORY_CHANGE_EVENT, onChange);
  };
}

const getServerSnapshot = (): undefined => undefined;

/**
 * Read one saved prediction by id from this browser.
 * Returns undefined while the server snapshot renders, null when it is missing.
 */
export function useStoredPrediction(ref: string): HistoryEntry | null | undefined {
  function getSnapshot(): HistoryEntry | null {
    let raw: string | null = null;
    try {
      raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
    } catch {
      raw = null;
    }
    const key = `${ref}::${raw ?? ""}`;
    if (key === cachedKey) return cachedEntry;
    cachedKey = key;
    cachedEntry = getStoredPrediction(ref);
    return cachedEntry;
  }
  return useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);
}
