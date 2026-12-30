import type { LoadRecipePayload, OutputMeta, RecipeEntry } from "./client";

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

export interface ReusePlan {
  recipe: RecipeEntry;
  params: Record<string, unknown>;
  loadDraft: LoadRecipePayload;
  needsRecipeLoad: boolean;
}

export function buildReusePlan(
  meta: OutputMeta | null | undefined,
  recipes: RecipeEntry[],
  selectedRecipeId: string,
  loadedRecipeId: string | null,
  currentLoadDrafts: Record<string, LoadRecipePayload>,
): ReusePlan | null {
  if (!meta?.params) return null;
  const targetId = meta.recipe || selectedRecipeId;
  const match = recipes.find((r) => r.id === targetId);
  if (!match) return null;

  const params: Record<string, unknown> = {
    ...structuredClone(match.default_params || {}),
    ...structuredClone(meta.params || {}),
  };
  if (Array.isArray(params.shots)) {
    params.shots = (params.shots as Array<Record<string, unknown>>).map((raw) => {
      if (!raw || typeof raw !== "object") return raw;
      const next: Record<string, unknown> = { ...raw };
      const rawDur = Number(next.duration_sec);
      const rawFrames = Number(next.frames);
      if (Number.isFinite(rawDur) && rawDur > 0) {
        next.duration_sec = Math.round(rawDur * 10) / 10;
      } else if (Number.isFinite(rawFrames) && rawFrames > 0) {
        next.duration_sec = Math.round((rawFrames / 24) * 10) / 10;
      }
      delete next.frames;
      return next;
    });
  }
  if (
    params.duration_sec === undefined &&
    typeof params.frames === "number" &&
    Number.isFinite(params.frames) &&
    params.frames > 0
  ) {
    params.duration_sec = Math.round((params.frames / 24) * 10) / 10;
  }
  delete params.frames;

  const baseDraft = currentLoadDrafts[match.id] ?? match.default_load;
  const residency =
    meta.residency && match.residency_options.includes(meta.residency)
      ? meta.residency
      : baseDraft.residency;
  const models: Record<string, unknown> = {
    ...structuredClone(baseDraft.models || {}),
  };
  if (meta.models && typeof meta.models === "object") {
    for (const [k, v] of Object.entries(meta.models)) {
      if (v !== undefined && v !== null) {
        models[k] = structuredClone(v);
      }
    }
  }

  const loadDraft: LoadRecipePayload = {
    recipe: match.id,
    residency,
    models,
  };

  const needsRecipeLoad = !loadedRecipeId || loadedRecipeId !== match.id;
  return { recipe: match, params, loadDraft, needsRecipeLoad };
}
