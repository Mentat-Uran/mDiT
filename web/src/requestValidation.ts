import type {
  FieldSpec,
  LoadRecipePayload,
  MditRequestDocument,
  ModelFieldSpec,
  RecipeEntry,
  ScannedModels,
} from "./api";
import { formatMessage, getMessages, type Locale, type Messages } from "./i18n";

export interface ValidationOutcome {
  ok: boolean;
  errors: string[];
  recipe?: RecipeEntry;
  loadPayload?: LoadRecipePayload;
  params?: Record<string, unknown>;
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
  errors: string[],
  v: Messages["validation"],
): unknown {
  const candidates = scanned?.categories?.[slot.category] ?? null;

  if (slot.kind === "lora_list") {
    if (val === undefined || val === null) {
      return [];
    }
    if (!Array.isArray(val)) {
      errors.push(formatMessage(v.modelsArrayRequired, { key: slot.key }));
      return [];
    }
    const normalized: Array<{ path: string; strength: number }> = [];
    val.forEach((entry, idx) => {
      if (!isPlainObject(entry)) {
        errors.push(formatMessage(v.modelsLoraEntryObject, { key: slot.key, idx }));
        return;
      }
      const p = entry.path;
      const s = entry.strength ?? 1.0;
      if (typeof p !== "string" || !p.trim()) {
        errors.push(formatMessage(v.modelsLoraPathRequired, { key: slot.key, idx }));
        return;
      }
      if (p.includes("..")) {
        errors.push(
          formatMessage(v.modelsPathTraversal, {
            path: `models.${slot.key}[${idx}].path`,
          }),
        );
        return;
      }
      if (typeof s !== "number" || !Number.isFinite(s)) {
        errors.push(formatMessage(v.modelsLoraStrengthNumber, { key: slot.key, idx }));
        return;
      }
      const normPath = normalizeRelPath(p);
      if (
        candidates &&
        candidates.length > 0 &&
        !matchesScanned(normPath, slot.category, candidates)
      ) {
        errors.push(
          formatMessage(v.modelsFileNotFound, {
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
      errors.push(
        formatMessage(v.modelsMissingRequired, { key: slot.key, label: slot.label }),
      );
    }
    return "";
  }
  if (typeof val !== "string") {
    errors.push(formatMessage(v.modelsStringRequired, { key: slot.key }));
    return "";
  }
  if (val.includes("..")) {
    errors.push(
      formatMessage(v.modelsPathTraversal, { path: `models.${slot.key}` }),
    );
    return "";
  }
  const norm = normalizeRelPath(val);
  if (
    candidates &&
    candidates.length > 0 &&
    !matchesScanned(norm, slot.category, candidates)
  ) {
    errors.push(
      formatMessage(v.modelsFileNotFound, {
        path: `models.${slot.key}`,
        file: norm,
      }),
    );
  }
  return norm;
}

function validateParamField(
  field: FieldSpec,
  rawParams: Record<string, unknown>,
  errors: string[],
  v: Messages["validation"],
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
        errors.push(formatMessage(v.paramIntegerRequired, { key: axisKey }));
        continue;
      }
      if (val !== 0 && (val < min || val > max)) {
        errors.push(
          formatMessage(v.paramOutOfRange, { key: axisKey, min, max, value: val }),
        );
      } else if (step > 0 && val % step !== 0) {
        errors.push(
          formatMessage(v.paramMultipleOf, { key: axisKey, step, value: val }),
        );
      }
    }
    return;
  }

  const val = rawParams[field.key];
  if (val === undefined) {
    if (field.required) {
      errors.push(
        formatMessage(v.paramMissingRequired, { key: field.key, label: field.label }),
      );
    }
    return;
  }

  if (field.widget === "textarea" || field.widget === "text" || field.widget === "image") {
    if (typeof val !== "string") {
      errors.push(formatMessage(v.paramStringRequired, { key: field.key }));
    } else if (field.required && !val.trim()) {
      errors.push(formatMessage(v.paramEmptyRequired, { key: field.key }));
    }
    return;
  }

  if (field.widget === "image_list") {
    if (!Array.isArray(val)) {
      errors.push(formatMessage(v.paramImageArrayRequired, { key: field.key }));
      return;
    }
    const validItems = val.filter((x) => typeof x === "string" && x.trim().length > 0);
    if (validItems.length !== val.length) {
      errors.push(formatMessage(v.paramImageItemRequired, { key: field.key }));
    }
    const minCount = field.min ?? (field.required ? 1 : 0);
    if (validItems.length < minCount) {
      errors.push(
        formatMessage(v.paramImageMinCount, { key: field.key, min: minCount }),
      );
    }
    if (field.max !== undefined && validItems.length > field.max) {
      errors.push(
        formatMessage(v.paramImageMaxCount, { key: field.key, max: field.max }),
      );
    }
    return;
  }

  if (field.widget === "seed") {
    if (val === null) return;
    if (typeof val !== "number" || !Number.isInteger(val) || val < 0) {
      errors.push(formatMessage(v.paramSeedInvalid, { key: field.key }));
    }
    return;
  }

  if (field.widget === "integer") {
    if (typeof val !== "number" || !Number.isInteger(val)) {
      errors.push(formatMessage(v.paramIntegerRequired, { key: field.key }));
      return;
    }
    if (field.min !== undefined && val < field.min) {
      errors.push(
        formatMessage(v.paramMinValue, { key: field.key, min: field.min, value: val }),
      );
    }
    if (field.max !== undefined && val > field.max) {
      errors.push(
        formatMessage(v.paramMaxValue, { key: field.key, max: field.max, value: val }),
      );
    }
    return;
  }

  if (field.widget === "number") {
    if (typeof val !== "number" || !Number.isFinite(val)) {
      errors.push(formatMessage(v.paramNumberRequired, { key: field.key }));
      return;
    }
    if (field.min !== undefined && val < field.min) {
      errors.push(
        formatMessage(v.paramMinValue, { key: field.key, min: field.min, value: val }),
      );
    }
    if (field.max !== undefined && val > field.max) {
      errors.push(
        formatMessage(v.paramMaxValue, { key: field.key, max: field.max, value: val }),
      );
    }
    return;
  }

  if (field.widget === "boolean") {
    if (typeof val !== "boolean") {
      errors.push(formatMessage(v.paramBooleanRequired, { key: field.key }));
    }
    return;
  }

  if (field.widget === "select") {
    if (typeof val !== "string") {
      errors.push(formatMessage(v.paramStringRequired, { key: field.key }));
      return;
    }
    const allowed = (field.options ?? []).map((o) => o.value);
    if (allowed.length > 0 && !allowed.includes(val)) {
      errors.push(
        formatMessage(v.paramSelectInvalid, {
          key: field.key,
          value: val,
          allowed: allowed.join(", "),
        }),
      );
    }
  }
}

export function validateRequestJsonText(
  rawText: string,
  recipes: RecipeEntry[],
  scanned: ScannedModels | null,
  locale: Locale = "en",
): ValidationOutcome {
  const m = getMessages(locale);
  const v = m.validation;

  if (!rawText.trim()) {
    return { ok: false, errors: [v.emptyFile] };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return { ok: false, errors: [formatMessage(v.syntaxError, { error: msg })] };
  }

  if (!isPlainObject(parsed)) {
    return { ok: false, errors: [v.rootNotObject] };
  }

  const doc = parsed as unknown as MditRequestDocument & Record<string, unknown>;
  const errors: string[] = [];

  if (Array.isArray(doc.nodes) && !doc.recipe) {
    return { ok: false, errors: [v.legacyComfyui] };
  }

  if (typeof doc.recipe !== "string" || !doc.recipe.trim()) {
    return { ok: false, errors: [v.missingRecipe] };
  }

  const recipe = recipes.find((r) => r.id === doc.recipe);
  if (!recipe) {
    const avail = recipes.map((r) => r.id).join(", ") || m.common.none;
    return {
      ok: false,
      errors: [
        formatMessage(v.unregisteredRecipe, { recipe: doc.recipe, available: avail }),
      ],
    };
  }

  let residency = recipe.default_load.residency;
  if (doc.residency !== undefined) {
    if (typeof doc.residency !== "string") {
      errors.push(v.residencyString);
    } else if (!recipe.residency_options.includes(doc.residency)) {
      errors.push(
        formatMessage(v.residencyUnsupported, {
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
      errors.push(v.modelsNotObject);
    } else {
      const knownModelKeys = new Set(recipe.model_schema.map((s) => s.key));
      for (const k of Object.keys(doc.models)) {
        if (!knownModelKeys.has(k)) {
          errors.push(
            formatMessage(v.modelsUnknownKey, { recipe: recipe.id, key: k }),
          );
        }
      }
      for (const slot of recipe.model_schema) {
        if (slot.key in doc.models) {
          normalizedModels[slot.key] = validateModelSlot(
            slot,
            doc.models[slot.key],
            scanned,
            errors,
            v,
          );
        } else if (slot.required && !normalizedModels[slot.key]) {
          errors.push(
            formatMessage(v.modelsMissingRequired, {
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
      errors.push(v.paramsNotObject);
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
          errors.push(
            formatMessage(v.paramsUnknownKey, { recipe: recipe.id, key: k }),
          );
        }
      }
      for (const field of recipe.request_schema) {
        validateParamField(field, doc.params, errors, v);
      }
      Object.assign(mergedParams, structuredClone(doc.params));
    }
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  return {
    ok: true,
    errors: [],
    recipe,
    loadPayload: {
      recipe: recipe.id,
      residency,
      models: normalizedModels,
    },
    params: mergedParams,
  };
}
