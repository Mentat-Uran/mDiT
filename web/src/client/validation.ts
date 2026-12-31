import type {
  FieldSpec,
  LoadRecipePayload,
  MditRequestDocument,
  ModelFieldSpec,
  RecipeEntry,
  ScannedModels,
} from "./types";

export type ValidationIssueCode =
  | "emptyFile"
  | "syntaxError"
  | "rootNotObject"
  | "legacyComfyui"
  | "missingRecipe"
  | "unregisteredRecipe"
  | "residencyString"
  | "residencyUnsupported"
  | "modelsNotObject"
  | "modelsUnknownKey"
  | "modelsArrayRequired"
  | "modelsLoraEntryObject"
  | "modelsLoraPathRequired"
  | "modelsPathTraversal"
  | "modelsLoraStrengthNumber"
  | "modelsFileNotFound"
  | "modelsMissingRequired"
  | "modelsStringRequired"
  | "paramsNotObject"
  | "paramsUnknownKey"
  | "paramIntegerRequired"
  | "paramOutOfRange"
  | "paramMultipleOf"
  | "paramMissingRequired"
  | "paramStringRequired"
  | "paramEmptyRequired"
  | "paramImageArrayRequired"
  | "paramImageItemRequired"
  | "paramImageMinCount"
  | "paramImageMaxCount"
  | "paramSeedInvalid"
  | "paramMinValue"
  | "paramMaxValue"
  | "paramNumberRequired"
  | "paramBooleanRequired"
  | "paramSelectInvalid";

export interface ValidationIssue {
  code: ValidationIssueCode;
  params?: Record<string, string | number>;
  /** Canonical English fallback message for headless/non-localized callers. */
  message: string;
}

export interface RequestValidationResult {
  ok: boolean;
  issues: ValidationIssue[];
  recipe?: RecipeEntry;
  loadPayload?: LoadRecipePayload;
  params?: Record<string, unknown>;
}

const DEFAULT_TEMPLATES: Record<ValidationIssueCode, string> = {
  emptyFile: "JSON file is empty.",
  syntaxError: "JSON syntax error: {error}",
  rootNotObject: "JSON root must be an object ({ ... }).",
  legacyComfyui:
    "Detected legacy ComfyUI workflow JSON (contains 'nodes' without 'recipe'). Please import an mdit request JSON with 'recipe', 'models', and 'params'.",
  missingRecipe: "Missing required field 'recipe' (e.g. \"krea2/t2i\").",
  unregisteredRecipe:
    "Unregistered recipe '{recipe}'. Available recipes: {available}",
  residencyString: "'residency' must be a string.",
  residencyUnsupported:
    "Unsupported residency '{value}'. Allowed: {allowed}",
  modelsNotObject: "'models' must be a JSON object.",
  modelsUnknownKey: "Recipe '{recipe}' does not define model slot 'models.{key}'.",
  modelsArrayRequired: "'models.{key}' must be an array.",
  modelsLoraEntryObject: "'models.{key}[{idx}]' must be an object.",
  modelsLoraPathRequired:
    "'models.{key}[{idx}].path' must be a non-empty string.",
  modelsPathTraversal: "'{path}' must not contain '..' path traversal.",
  modelsLoraStrengthNumber:
    "'models.{key}[{idx}].strength' must be a finite number.",
  modelsFileNotFound:
    "'{path}' points to '{file}', which was not found in the local models directory.",
  modelsMissingRequired:
    "Missing required model slot 'models.{key}' ({label}).",
  modelsStringRequired: "'models.{key}' must be a string path.",
  paramsNotObject: "'params' must be a JSON object.",
  paramsUnknownKey: "Recipe '{recipe}' does not accept parameter 'params.{key}'.",
  paramIntegerRequired: "'params.{key}' must be an integer.",
  paramOutOfRange:
    "'params.{key}' must be within [{min}, {max}] (got {value}).",
  paramMultipleOf:
    "'params.{key}' must be a multiple of {step} (got {value}).",
  paramMissingRequired: "Missing required parameter 'params.{key}' ({label}).",
  paramStringRequired: "'params.{key}' must be a string.",
  paramEmptyRequired: "'params.{key}' cannot be empty.",
  paramImageArrayRequired: "'params.{key}' must be an image array.",
  paramImageItemRequired:
    "Each item in 'params.{key}' must be a non-empty string.",
  paramImageMinCount: "'params.{key}' requires at least {min} image(s).",
  paramImageMaxCount: "'params.{key}' allows at most {max} image(s).",
  paramSeedInvalid: "'params.{key}' must be a non-negative integer or null.",
  paramMinValue: "'params.{key}' must be >= {min} (got {value}).",
  paramMaxValue: "'params.{key}' must be <= {max} (got {value}).",
  paramNumberRequired: "'params.{key}' must be a finite number.",
  paramBooleanRequired: "'params.{key}' must be a boolean (true/false).",
  paramSelectInvalid:
    "'params.{key}' value '{value}' is not supported. Allowed: {allowed}",
};

function interpolate(
  template: string,
  params?: Record<string, string | number>,
): string {
  if (!params) return template;
  return template.replace(/\{(\w+)\}/g, (_, k: string) =>
    params[k] !== undefined ? String(params[k]) : `{${k}}`,
  );
}

function makeIssue(
  code: ValidationIssueCode,
  params?: Record<string, string | number>,
): ValidationIssue {
  return {
    code,
    params,
    message: interpolate(DEFAULT_TEMPLATES[code], params),
  };
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

function normalizeRelPath(raw: string): string {
  return raw.trim().replace(/\\/g, "/");
}

function matchesScanned(
  rawPath: string,
  category: string,
  candidates: string[],
): boolean {
  const norm = normalizeRelPath(rawPath);
  if (candidates.includes(norm)) return true;
  if (candidates.includes(`${category}/${norm}`)) return true;
  return false;
}

function validateModelSlot(
  slot: ModelFieldSpec,
  val: unknown,
  scanned: ScannedModels | null,
  issues: ValidationIssue[],
): unknown {
  const candidates = scanned?.categories?.[slot.category] ?? null;

  if (slot.kind === "lora_list") {
    if (val === undefined || val === null) {
      return [];
    }
    if (!Array.isArray(val)) {
      issues.push(makeIssue("modelsArrayRequired", { key: slot.key }));
      return [];
    }
    const normalized: Array<{ path: string; strength: number }> = [];
    val.forEach((entry, idx) => {
      if (!isPlainObject(entry)) {
        issues.push(makeIssue("modelsLoraEntryObject", { key: slot.key, idx }));
        return;
      }
      const p = entry.path;
      const s = entry.strength ?? 1.0;
      if (typeof p !== "string" || !p.trim()) {
        issues.push(makeIssue("modelsLoraPathRequired", { key: slot.key, idx }));
        return;
      }
      if (p.includes("..")) {
        issues.push(
          makeIssue("modelsPathTraversal", {
            path: `models.${slot.key}[${idx}].path`,
          }),
        );
        return;
      }
      if (typeof s !== "number" || !Number.isFinite(s)) {
        issues.push(makeIssue("modelsLoraStrengthNumber", { key: slot.key, idx }));
        return;
      }
      const normPath = normalizeRelPath(p);
      if (
        candidates &&
        candidates.length > 0 &&
        !matchesScanned(normPath, slot.category, candidates)
      ) {
        issues.push(
          makeIssue("modelsFileNotFound", {
            path: `models.${slot.key}[${idx}]`,
            file: normPath,
          }),
        );
      }
      normalized.push({ path: normPath, strength: s });
    });
    return normalized;
  }

  if (val === undefined || val === null || val === "") {
    if (slot.required) {
      issues.push(
        makeIssue("modelsMissingRequired", { key: slot.key, label: slot.label }),
      );
    }
    return "";
  }
  if (typeof val !== "string") {
    issues.push(makeIssue("modelsStringRequired", { key: slot.key }));
    return "";
  }
  if (val.includes("..")) {
    issues.push(makeIssue("modelsPathTraversal", { path: `models.${slot.key}` }));
    return "";
  }
  const norm = normalizeRelPath(val);
  if (
    candidates &&
    candidates.length > 0 &&
    !matchesScanned(norm, slot.category, candidates)
  ) {
    issues.push(
      makeIssue("modelsFileNotFound", {
        path: `models.${slot.key}`,
        file: norm,
      }),
    );
  }
  return norm;
}

function hasActiveStoryboard(
  schema: FieldSpec[],
  rawParams: Record<string, unknown>,
): boolean {
  return schema.some(
    (f) => f.widget === "storyboard" && Array.isArray(rawParams[f.key]) && (rawParams[f.key] as unknown[]).length > 0,
  );
}

function validateParamField(
  field: FieldSpec,
  rawParams: Record<string, unknown>,
  schema: FieldSpec[],
  issues: ValidationIssue[],
): void {
  if (field.widget === "resolution") {
    const wk = field.width_key || "width";
    const hk = field.height_key || "height";
    const step = field.step ?? 16;
    const min = field.min ?? 16;
    const max = field.max ?? 8192;

    for (const axisKey of [wk, hk]) {
      const val = rawParams[axisKey];
      if (val === undefined) continue;
      if (typeof val !== "number" || !Number.isInteger(val)) {
        issues.push(makeIssue("paramIntegerRequired", { key: axisKey }));
        continue;
      }
      if (val !== 0 && (val < min || val > max)) {
        issues.push(
          makeIssue("paramOutOfRange", { key: axisKey, min, max, value: val }),
        );
      } else if (step > 0 && val % step !== 0) {
        issues.push(
          makeIssue("paramMultipleOf", { key: axisKey, step, value: val }),
        );
      }
    }
    return;
  }

  const val = rawParams[field.key];
  const coveredByStoryboard =
    (field.key === "prompt" || field.key === "duration_sec") &&
    hasActiveStoryboard(schema, rawParams);
  if (val === undefined) {
    if (field.required && !coveredByStoryboard) {
      issues.push(
        makeIssue("paramMissingRequired", { key: field.key, label: field.label }),
      );
    }
    return;
  }

  if (field.widget === "storyboard") {
    if (!Array.isArray(val)) {
      issues.push(makeIssue("paramImageArrayRequired", { key: field.key }));
      return;
    }
    if (field.max !== undefined && val.length > field.max) {
      issues.push(makeIssue("paramMaxValue", { key: field.key, max: field.max, value: val.length }));
    }
    for (const item of val) {
      if (!isPlainObject(item) || typeof item.prompt !== "string" || !item.prompt.trim()) {
        issues.push(makeIssue("paramEmptyRequired", { key: field.key }));
        break;
      }
    }
    return;
  }

  if (field.widget === "textarea" || field.widget === "text" || field.widget === "image") {
    if (typeof val !== "string") {
      issues.push(makeIssue("paramStringRequired", { key: field.key }));
    } else if (field.required && !coveredByStoryboard && !val.trim()) {
      issues.push(makeIssue("paramEmptyRequired", { key: field.key }));
    }
    return;
  }

  if (
    field.widget === "image_list" ||
    field.widget === "video_list" ||
    field.widget === "audio_list"
  ) {
    if (!Array.isArray(val)) {
      issues.push(makeIssue("paramImageArrayRequired", { key: field.key }));
      return;
    }
    const validItems = val.filter((x) => typeof x === "string" && x.trim().length > 0);
    if (validItems.length !== val.length) {
      issues.push(makeIssue("paramImageItemRequired", { key: field.key }));
    }
    const minCount = field.min ?? (field.required ? 1 : 0);
    if (validItems.length < minCount) {
      issues.push(makeIssue("paramImageMinCount", { key: field.key, min: minCount }));
    }
    if (field.max !== undefined && validItems.length > field.max) {
      issues.push(makeIssue("paramImageMaxCount", { key: field.key, max: field.max }));
    }
    return;
  }

  if (field.widget === "seed") {
    if (val === null) return;
    if (typeof val !== "number" || !Number.isInteger(val) || val < 0) {
      issues.push(makeIssue("paramSeedInvalid", { key: field.key }));
    }
    return;
  }

  if (field.widget === "integer") {
    if (typeof val !== "number" || !Number.isInteger(val)) {
      issues.push(makeIssue("paramIntegerRequired", { key: field.key }));
      return;
    }
    if (field.min !== undefined && val < field.min) {
      issues.push(makeIssue("paramMinValue", { key: field.key, min: field.min, value: val }));
    }
    if (field.max !== undefined && val > field.max) {
      issues.push(makeIssue("paramMaxValue", { key: field.key, max: field.max, value: val }));
    }
    return;
  }

  if (field.widget === "number") {
    if (typeof val !== "number" || !Number.isFinite(val)) {
      issues.push(makeIssue("paramNumberRequired", { key: field.key }));
      return;
    }
    if (field.min !== undefined && val < field.min) {
      issues.push(makeIssue("paramMinValue", { key: field.key, min: field.min, value: val }));
    }
    if (field.max !== undefined && val > field.max) {
      issues.push(makeIssue("paramMaxValue", { key: field.key, max: field.max, value: val }));
    }
    return;
  }

  if (field.widget === "boolean") {
    if (typeof val !== "boolean") {
      issues.push(makeIssue("paramBooleanRequired", { key: field.key }));
    }
    return;
  }

  if (field.widget === "select") {
    if (typeof val !== "string") {
      issues.push(makeIssue("paramStringRequired", { key: field.key }));
      return;
    }
    const allowed = (field.options ?? []).map((o) => o.value);
    if (allowed.length > 0 && !allowed.includes(val)) {
      issues.push(
        makeIssue("paramSelectInvalid", {
          key: field.key,
          value: val,
          allowed: allowed.join(", "),
        }),
      );
    }
  }
}

/**
 * Pure schema-driven validator for mdit Request JSON documents.
 * Returns structured `ValidationIssue` entries (code + params + canonical English
 * fallback) so presentation layers can localize without duplicating schema rules.
 */
export function validateRequestDocument(
  rawText: string,
  recipes: RecipeEntry[],
  scanned: ScannedModels | null,
): RequestValidationResult {
  if (!rawText.trim()) {
    return { ok: false, issues: [makeIssue("emptyFile")] };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return { ok: false, issues: [makeIssue("syntaxError", { error: msg })] };
  }

  if (!isPlainObject(parsed)) {
    return { ok: false, issues: [makeIssue("rootNotObject")] };
  }

  const doc = parsed as unknown as MditRequestDocument & Record<string, unknown>;
  const issues: ValidationIssue[] = [];

  if (Array.isArray(doc.nodes) && !doc.recipe) {
    return { ok: false, issues: [makeIssue("legacyComfyui")] };
  }

  if (typeof doc.recipe !== "string" || !doc.recipe.trim()) {
    return { ok: false, issues: [makeIssue("missingRecipe")] };
  }

  const recipe = recipes.find((r) => r.id === doc.recipe);
  if (!recipe) {
    const avail = recipes.map((r) => r.id).join(", ") || "none";
    return {
      ok: false,
      issues: [
        makeIssue("unregisteredRecipe", { recipe: doc.recipe, available: avail }),
      ],
    };
  }

  let residency = recipe.default_load.residency;
  if (doc.residency !== undefined) {
    if (typeof doc.residency !== "string") {
      issues.push(makeIssue("residencyString"));
    } else if (!recipe.residency_options.includes(doc.residency)) {
      issues.push(
        makeIssue("residencyUnsupported", {
          value: doc.residency,
          allowed: recipe.residency_options.join(", "),
        }),
      );
    } else {
      residency = doc.residency;
    }
  }

  const normalizedModels: Record<string, unknown> = structuredClone(
    recipe.default_load.models || {},
  );
  if (doc.models !== undefined) {
    if (!isPlainObject(doc.models)) {
      issues.push(makeIssue("modelsNotObject"));
    } else {
      const knownModelKeys = new Set(recipe.model_schema.map((s) => s.key));
      for (const k of Object.keys(doc.models)) {
        if (!knownModelKeys.has(k)) {
          issues.push(makeIssue("modelsUnknownKey", { recipe: recipe.id, key: k }));
        }
      }
      for (const slot of recipe.model_schema) {
        if (slot.key in doc.models) {
          normalizedModels[slot.key] = validateModelSlot(
            slot,
            doc.models[slot.key],
            scanned,
            issues,
          );
        } else if (slot.required && !normalizedModels[slot.key]) {
          issues.push(
            makeIssue("modelsMissingRequired", {
              key: slot.key,
              label: slot.label,
            }),
          );
        }
      }
    }
  }

  const mergedParams: Record<string, unknown> = structuredClone(
    recipe.default_params || {},
  );
  if (doc.params !== undefined) {
    if (!isPlainObject(doc.params)) {
      issues.push(makeIssue("paramsNotObject"));
    } else {
      const knownParamKeys = new Set<string>();
      for (const f of recipe.request_schema) {
        if (f.widget === "resolution") {
          knownParamKeys.add(f.width_key || "width");
          knownParamKeys.add(f.height_key || "height");
        } else {
          knownParamKeys.add(f.key);
        }
      }
      knownParamKeys.add("png_compress");
      knownParamKeys.add("jpeg_quality");

      for (const k of Object.keys(doc.params)) {
        if (!knownParamKeys.has(k)) {
          issues.push(makeIssue("paramsUnknownKey", { recipe: recipe.id, key: k }));
        }
      }
      for (const field of recipe.request_schema) {
        validateParamField(field, doc.params, recipe.request_schema, issues);
      }
      Object.assign(mergedParams, structuredClone(doc.params));
    }
  }

  if (issues.length > 0) {
    return { ok: false, issues };
  }

  return {
    ok: true,
    issues: [],
    recipe,
    loadPayload: {
      recipe: recipe.id,
      residency,
      models: normalizedModels,
    },
    params: mergedParams,
  };
}
