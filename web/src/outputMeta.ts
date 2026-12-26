import type { OutputMeta } from "./client";

export function shortPathName(p: string): string {
  const parts = p.replace(/\\/g, "/").split("/");
  return parts[parts.length - 1] || p;
}

export function formatParamValue(v: unknown): string {
  if (v === null || v === undefined) return "null";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") return String(v);
  if (typeof v === "string") return v;
  return JSON.stringify(v);
}

export function formatTimestamp(ms: number | undefined): string {
  if (!ms) return "-";
  const d = new Date(ms);
  return Number.isNaN(d.getTime()) ? "-" : d.toLocaleString();
}

export function extractPromptText(meta: OutputMeta | null | undefined): string {
  if (!meta) return "";
  const p = meta.params?.prompt;
  if (typeof p === "string") return p;
  return meta.prompt ?? "";
}

export function extractNegativePrompt(meta: OutputMeta | null | undefined): string {
  const p = meta?.params?.negative_prompt;
  return typeof p === "string" ? p : "";
}

export function buildExportableRequestJson(meta: OutputMeta | null | undefined): string | null {
  if (!meta?.recipe) return null;
  return JSON.stringify(
    {
      recipe: meta.recipe,
      residency: meta.residency,
      models: meta.models,
      params: meta.params,
    },
    null,
    2,
  );
}
