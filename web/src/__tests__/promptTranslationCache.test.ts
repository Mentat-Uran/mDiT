import { beforeEach, describe, expect, it } from "vitest";
import {
  clearPromptTranslationCache,
  getCachedPromptTranslation,
  setCachedPromptTranslation,
} from "../promptTranslationCache";

describe("promptTranslationCache", () => {
  beforeEach(() => {
    clearPromptTranslationCache();
  });

  it("caches translations per locale+prompt and persists to localStorage", () => {
    expect(getCachedPromptTranslation("zh-CN", "orange cat")).toBeUndefined();
    setCachedPromptTranslation("zh-CN", "orange cat", "橘猫");
    setCachedPromptTranslation("en", "橘猫", "orange cat");

    expect(getCachedPromptTranslation("zh-CN", "orange cat")).toBe("橘猫");
    expect(getCachedPromptTranslation("en", "橘猫")).toBe("orange cat");
    expect(getCachedPromptTranslation("en", "orange cat")).toBeUndefined();

    const raw = localStorage.getItem("mdit_prompt_translations_v1");
    expect(raw).toContain("橘猫");
  });

  it("evicts oldest entries beyond max capacity (LRU)", () => {
    for (let i = 0; i < 260; i++) {
      setCachedPromptTranslation("zh-CN", `prompt-${i}`, `译文-${i}`);
    }
    expect(getCachedPromptTranslation("zh-CN", "prompt-0")).toBeUndefined();
    expect(getCachedPromptTranslation("zh-CN", "prompt-3")).toBeUndefined();
    expect(getCachedPromptTranslation("zh-CN", "prompt-4")).toBe("译文-4");
    expect(getCachedPromptTranslation("zh-CN", "prompt-259")).toBe("译文-259");
  });
});
