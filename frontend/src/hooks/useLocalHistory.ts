"use client";

import { useSyncExternalStore } from "react";
import { HISTORY_CHANGE_EVENT, HISTORY_STORAGE_KEY, loadHistory } from "@/lib/history";
import type { HistoryEntry } from "@/lib/types";

const SERVER_SNAPSHOT: HistoryEntry[] = [];
let cachedRaw: string | null | undefined;
let cachedEntries: HistoryEntry[] = [];

function getSnapshot(): HistoryEntry[] {
  let raw: string | null = null;
  try {
    raw = window.localStorage.getItem(HISTORY_STORAGE_KEY);
  } catch {
    raw = null;
  }
  if (raw === cachedRaw) return cachedEntries;
  cachedRaw = raw;
  cachedEntries = loadHistory();
  return cachedEntries;
}

function getServerSnapshot(): HistoryEntry[] {
  return SERVER_SNAPSHOT;
}

function subscribe(onChange: () => void): () => void {
  window.addEventListener("storage", onChange);
  window.addEventListener(HISTORY_CHANGE_EVENT, onChange);
  return () => {
    window.removeEventListener("storage", onChange);
    window.removeEventListener(HISTORY_CHANGE_EVENT, onChange);
  };
}

/** Read saved prediction history from this browser, with empty history on the server. */
export function useLocalHistory(): HistoryEntry[] {
  return useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);
}
