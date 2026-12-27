const STORAGE_KEY = "mdit_prompt_translations_v1";
const MAX_ENTRIES = 256;

interface StoredEntry {
  key: string;
  value: string;
}

const memoryCache = new Map<string, string>();
let hydrated = false;

function hydrateOnce(): void {
  if (hydrated) return;
  hydrated = true;
  try {
    if (typeof localStorage === "undefined") return;
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return;
    for (const item of parsed as StoredEntry[]) {
      if (item && typeof item.key === "string" && typeof item.value === "string") {
        memoryCache.set(item.key, item.value);
      }
    }
  } catch {
    // ignore corrupt/unavailable storage
  }
}

function persist(): void {
  try {
    if (typeof localStorage === "undefined") return;
    const arr: StoredEntry[] = [];
    for (const [key, value] of memoryCache) {
      arr.push({ key, value });
    }
    localStorage.setItem(STORAGE_KEY, JSON.stringify(arr));
  } catch {
    // ignore storage quota/privacy errors
  }
}

export function makePromptTranslationKey(locale: string, prompt: string): string {
  return `${locale}\0${prompt}`;
}

export function getCachedPromptTranslation(
  locale: string,
  prompt: string,
): string | undefined {
  if (!prompt) return undefined;
  hydrateOnce();
  const key = makePromptTranslationKey(locale, prompt);
  const hit = memoryCache.get(key);
  if (hit !== undefined) {
    // Refresh LRU order.
    memoryCache.delete(key);
    memoryCache.set(key, hit);
  }
  return hit;
}

export function setCachedPromptTranslation(
  locale: string,
  prompt: string,
  translation: string,
): void {
  if (!prompt || !translation) return;
  hydrateOnce();
  const key = makePromptTranslationKey(locale, prompt);
  memoryCache.delete(key);
  memoryCache.set(key, translation);
  while (memoryCache.size > MAX_ENTRIES) {
    const oldest = memoryCache.keys().next().value;
    if (oldest === undefined) break;
    memoryCache.delete(oldest);
  }
  persist();
}

export function clearPromptTranslationCache(): void {
  memoryCache.clear();
  hydrated = true;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    // ignore
  }
}
