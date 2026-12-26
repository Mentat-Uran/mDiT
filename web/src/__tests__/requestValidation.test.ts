import { describe, expect, it } from "vitest";
import type { RecipeEntry, ScannedModels } from "../client";
import {
  isExternalFileDrag,
  isJsonRequestFile,
  isPotentialJsonFileDrag,
  validateRequestJsonText,
} from "../requestValidation";

const SAMPLE_RECIPES: RecipeEntry[] = [
  {
    id: "krea2/t2i",
    family: "krea2",
    label: "Krea 2 · Text-to-Image",
    description: "Test descriptor",
    active: false,
    loaded: false,
    residency_options: ["dit_resident", "all_resident", "stage_partitioned"],
    model_schema: [
      { key: "text_encoder", label: "TE", kind: "model_file", category: "text_encoders", required: true },
      { key: "dit", label: "DiT", kind: "model_file", category: "diffusion_models", required: true },
      { key: "vae", label: "VAE", kind: "model_file", category: "vae", required: true },
      { key: "loras", label: "LoRAs", kind: "lora_list", category: "loras", required: false },
    ],
    request_schema: [
      { key: "prompt", label: "Prompt", group: "primary", widget: "textarea", default: "", required: true },
      { key: "negative_prompt", label: "Neg", group: "primary", widget: "textarea", default: "", required: false },
      {
        key: "resolution",
        label: "Resolution",
        group: "primary",
        widget: "resolution",
        default: { width: 1024, height: 1024 },
        required: true,
        min: 256,
        max: 4096,
        step: 16,
        width_key: "width",
        height_key: "height",
      },
      { key: "steps", label: "Steps", group: "sampling", widget: "integer", default: 8, required: true, min: 1, max: 60 },
      { key: "cfg_scale", label: "CFG", group: "sampling", widget: "number", default: 1.0, min: 0.5, max: 15.0 },
      { key: "shift", label: "Shift", group: "sampling", widget: "number", default: 1.15, min: 0.1, max: 5.0 },
      { key: "seed", label: "Seed", group: "sampling", widget: "seed", default: null },
      {
        key: "image_format",
        label: "Format",
        group: "advanced",
        widget: "select",
        default: "png",
        options: [
          { value: "png", label: "PNG" },
          { value: "jpeg", label: "JPEG" },
          { value: "webp", label: "WebP" },
        ],
      },
      { key: "use_cuda_graph", label: "CUDA Graph", group: "advanced", widget: "boolean", default: true },
    ],
    default_load: {
      recipe: "krea2/t2i",
      residency: "dit_resident",
      models: {
        text_encoder: "text_encoders/te.safetensors",
        dit: "diffusion_models/dit.safetensors",
        vae: "vae/vae.safetensors",
        loras: [],
      },
    },
    default_params: {
      prompt: "",
      negative_prompt: "",
      width: 1024,
      height: 1024,
      steps: 8,
      cfg_scale: 1.0,
      shift: 1.15,
      seed: null,
      image_format: "png",
      use_cuda_graph: true,
    },
    residency: null,
    startup_load_ms: null,
    active_models: null,
    pipeline: null,
  },
];

const SCANNED: ScannedModels = {
  models_dir: "models",
  categories: {
    text_encoders: ["text_encoders/te.safetensors"],
    diffusion_models: ["diffusion_models/dit.safetensors"],
    vae: ["vae/vae.safetensors"],
    loras: ["loras/style_a.safetensors"],
  },
};

describe("validateRequestJsonText", () => {
  it("accepts a valid request JSON and normalizes paths", () => {
    const res = validateRequestJsonText(
      JSON.stringify({
        recipe: "krea2/t2i",
        residency: "dit_resident",
        models: {
          text_encoder: "text_encoders/te.safetensors",
          dit: "diffusion_models/dit.safetensors",
          vae: "vae/vae.safetensors",
          loras: [{ path: "loras\\style_a.safetensors", strength: 0.45 }],
        },
        params: {
          prompt: "alpine observatory",
          width: 1920,
          height: 1088,
          steps: 8,
          seed: 42,
          cfg_scale: 1.0,
          use_cuda_graph: true,
          image_format: "png",
        },
      }),
      SAMPLE_RECIPES,
      SCANNED,
      "en",
    );
    expect(res.ok).toBe(true);
    expect(res.errors).toEqual([]);
    expect(res.recipe?.id).toBe("krea2/t2i");
    expect(res.loadPayload?.models.loras).toEqual([
      { path: "loras/style_a.safetensors", strength: 0.45 },
    ]);
    expect(res.params?.width).toBe(1920);
  });

  it("rejects empty text, syntax errors, and non-object roots in both en and zh-CN", () => {
    expect(validateRequestJsonText("   ", SAMPLE_RECIPES, SCANNED, "en").ok).toBe(false);

    const synEn = validateRequestJsonText("{broken", SAMPLE_RECIPES, SCANNED, "en");
    expect(synEn.ok).toBe(false);
    expect(synEn.errors[0]).toMatch(/JSON syntax error/);

    const synZh = validateRequestJsonText("{broken", SAMPLE_RECIPES, SCANNED, "zh-CN");
    expect(synZh.ok).toBe(false);
    expect(synZh.errors[0]).toMatch(/JSON 语法/);

    const arr = validateRequestJsonText("[1,2,3]", SAMPLE_RECIPES, SCANNED, "en");
    expect(arr.ok).toBe(false);
    expect(arr.errors[0]).toMatch(/JSON root must be an object/);
  });

  it("detects legacy ComfyUI workflow JSON explicitly", () => {
    const res = validateRequestJsonText(
      JSON.stringify({ nodes: [{ id: 1, type: "KSampler" }], links: [] }),
      SAMPLE_RECIPES,
      SCANNED,
      "en",
    );
    expect(res.ok).toBe(false);
    expect(res.errors[0]).toMatch(/ComfyUI/);
  });

  it("rejects unregistered recipe and collects all field errors cleanly", () => {
    const unknown = validateRequestJsonText(
      JSON.stringify({ recipe: "flux/unknown" }),
      SAMPLE_RECIPES,
      SCANNED,
      "en",
    );
    expect(unknown.ok).toBe(false);
    expect(unknown.errors[0]).toMatch(/Unregistered recipe/);

    const bad = validateRequestJsonText(
      JSON.stringify({
        recipe: "krea2/t2i",
        residency: "invalid_mode",
        models: {
          dit: "diffusion_models/missing.safetensors",
          unknown_slot: "foo",
          loras: [{ path: "../evil.safetensors", strength: "bad" }],
        },
        params: {
          prompt: "  ",
          height: 1080,
          steps: 999,
          seed: -5,
          image_format: "bmp",
          use_cuda_graph: "yes",
          extra_bogus: 1,
        },
      }),
      SAMPLE_RECIPES,
      SCANNED,
      "en",
    );
    expect(bad.ok).toBe(false);
    expect(bad.errors.length).toBeGreaterThanOrEqual(9);
    expect(bad.errors.some((e) => e.includes("multiple of 16"))).toBe(true);
    expect(bad.errors.some((e) => e.includes("extra_bogus"))).toBe(true);
  });

  it("distinguishes external JSON file drags from in-page gallery/image drags", () => {
    expect(isJsonRequestFile({ name: "request.json", type: "application/json" })).toBe(true);
    expect(isJsonRequestFile({ name: "request.JSON", type: "" })).toBe(true);
    expect(isJsonRequestFile({ name: "output_001.png", type: "image/png" })).toBe(false);
    expect(isJsonRequestFile({ name: "photo.jpg", type: "image/jpeg" })).toBe(false);

    // In-page dragged <img> carries text/uri-list or text/html alongside Files -> rejected
    const inPageImgDrag = {
      types: ["text/uri-list", "text/html", "Files"],
      items: [{ kind: "file", type: "image/png" }],
    } as unknown as DataTransfer;
    expect(isExternalFileDrag(inPageImgDrag)).toBe(false);
    expect(isPotentialJsonFileDrag(inPageImgDrag)).toBe(false);

    // External OS PNG drag -> external file, NOT a JSON drag
    const externalPngDrag = {
      types: ["Files"],
      items: [{ kind: "file", type: "image/png" }],
    } as unknown as DataTransfer;
    expect(isExternalFileDrag(externalPngDrag)).toBe(true);
    expect(isPotentialJsonFileDrag(externalPngDrag)).toBe(false);

    // External OS JSON drag (with application/json or empty MIME during dragover) -> accepted
    const externalJsonDrag = {
      types: ["Files"],
      items: [{ kind: "file", type: "application/json" }],
    } as unknown as DataTransfer;
    expect(isPotentialJsonFileDrag(externalJsonDrag)).toBe(true);

    const externalJsonEmptyMime = {
      types: ["Files"],
      items: [{ kind: "file", type: "" }],
    } as unknown as DataTransfer;
    expect(isPotentialJsonFileDrag(externalJsonEmptyMime)).toBe(true);
  });
});
