import { normalizeBaseUrl } from "./client";

const STORAGE_KEY = "mdit_backend_url";

export function loadSavedBackendUrl(): string {
  try {
    return normalizeBaseUrl(localStorage.getItem(STORAGE_KEY) || "");
  } catch {
    return "";
  }
}

export function saveBackendUrl(url: string): string {
  const cleaned = normalizeBaseUrl(url);
  try {
    if (!cleaned) {
      localStorage.removeItem(STORAGE_KEY);
    } else {
      localStorage.setItem(STORAGE_KEY, cleaned);
    }
  } catch {
    // ignore storage quota / private mode errors
  }
  return cleaned;
}
