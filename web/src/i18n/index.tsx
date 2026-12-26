import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import type { FieldSpec, ModelFieldSpec, RecipeEntry, SelectOption } from "../client";
import { en } from "./locales/en";
import { zhCN } from "./locales/zh-CN";
import type { Locale, Messages } from "./types";

export type { Locale, Messages };

const LOCALE_STORAGE_KEY = "mdit_locale";

const DICTIONARIES: Record<Locale, Messages> = {
  en,
  "zh-CN": zhCN,
};

export function detectInitialLocale(): Locale {
  try {
    const saved = localStorage.getItem(LOCALE_STORAGE_KEY);
    if (saved === "en" || saved === "zh-CN") return saved;
  } catch {
    // ignore storage errors
  }
  if (typeof navigator !== "undefined") {
    const lang = (navigator.language || "").toLowerCase();
    if (lang.startsWith("zh")) return "zh-CN";
  }
  return "en";
}

export function formatMessage(
  template: string,
  vars?: Record<string, string | number>,
): string {
  if (!vars) return template;
  return template.replace(/\{(\w+)\}/g, (_, k: string) =>
    vars[k] !== undefined ? String(vars[k]) : `{${k}}`,
  );
}

export function getMessages(locale: Locale): Messages {
  return DICTIONARIES[locale] ?? en;
}

export interface I18nHelpers {
  locale: Locale;
  messages: Messages;
  setLocale: (next: Locale) => void;
  toggleLocale: () => void;
  fmt: (template: string, vars?: Record<string, string | number>) => string;
  recipeLabel: (recipe: RecipeEntry) => string;
  recipeDescription: (recipe: RecipeEntry) => string;
  modelSlotLabel: (recipeId: string, slot: ModelFieldSpec) => string;
  fieldLabel: (recipeId: string, field: FieldSpec) => string;
  fieldPlaceholder: (recipeId: string, field: FieldSpec) => string;
  fieldDescription: (recipeId: string, field: FieldSpec) => string | undefined;
  optionLabel: (fieldKey: string, opt: SelectOption) => string;
  residencyLabel: (residency: string) => string;
  residencyHint: (residency: string) => string | undefined;
  stageLabel: (stage: string) => string;
  timingLabel: (key: string) => string;
}

export function createI18nHelpers(
  locale: Locale,
  setLocale: (next: Locale) => void = () => {},
): I18nHelpers {
  const messages = getMessages(locale);
  return {
    locale,
    messages,
    setLocale,
    toggleLocale: () => setLocale(locale === "zh-CN" ? "en" : "zh-CN"),
    fmt: formatMessage,
    recipeLabel: (recipe) => messages.recipes[recipe.id]?.label ?? recipe.label,
    recipeDescription: (recipe) =>
      messages.recipes[recipe.id]?.description ?? recipe.description,
    modelSlotLabel: (recipeId, slot) =>
      messages.recipes[recipeId]?.models?.[slot.key] ??
      messages.modelSlots[slot.key] ??
      slot.label,
    fieldLabel: (recipeId, field) =>
      messages.recipes[recipeId]?.fields?.[field.key]?.label ??
      messages.fields[field.key]?.label ??
      field.label,
    fieldPlaceholder: (recipeId, field) =>
      messages.recipes[recipeId]?.fields?.[field.key]?.placeholder ??
      messages.fields[field.key]?.placeholder ??
      field.placeholder ??
      "",
    fieldDescription: (recipeId, field) =>
      messages.recipes[recipeId]?.fields?.[field.key]?.description ??
      messages.fields[field.key]?.description ??
      field.description,
    optionLabel: (fieldKey, opt) =>
      messages.options[fieldKey]?.[opt.value] ?? opt.label,
    residencyLabel: (residency) =>
      messages.residency[residency]?.label ?? residency,
    residencyHint: (residency) => messages.residency[residency]?.hint,
    stageLabel: (stage) => messages.stages[stage] ?? stage,
    timingLabel: (key) => messages.timings[key] ?? key,
  };
}

const I18nContext = createContext<I18nHelpers>(createI18nHelpers("en"));

export function I18nProvider({
  children,
  initialLocale,
}: {
  children: ReactNode;
  initialLocale?: Locale;
}) {
  const [locale, setLocaleState] = useState<Locale>(
    () => initialLocale ?? detectInitialLocale(),
  );

  const setLocale = useCallback((next: Locale) => {
    setLocaleState(next);
    try {
      localStorage.setItem(LOCALE_STORAGE_KEY, next);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    document.documentElement.lang = locale;
  }, [locale]);

  const value = useMemo(() => createI18nHelpers(locale, setLocale), [locale, setLocale]);

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nHelpers {
  return useContext(I18nContext);
}
