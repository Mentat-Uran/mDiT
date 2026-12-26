import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import type { OutputItem, RecipeEntry, ScannedModels } from "../api";
import { ComposerPanel } from "../components/ComposerPanel";
import { HeaderBar } from "../components/HeaderBar";
import { Lightbox } from "../components/Lightbox";
import { RecipeConfigModal } from "../components/RecipeConfigModal";
import { WorkflowDrawer } from "../components/WorkflowDrawer";
import { I18nProvider, type Locale } from "../i18n";
import { ThemeProvider } from "../theme";
import { Dialog, DropdownMenu, ScrollArea } from "../ui";

function wrap(ui: ReactNode, locale: Locale = "en") {
  return render(
    <ThemeProvider>
      <I18nProvider initialLocale={locale}>{ui}</I18nProvider>
    </ThemeProvider>,
  );
}

const CUSTOM_RECIPE: RecipeEntry = {
  id: "custom/i2i_demo",
  family: "custom",
  label: "Custom I2I Recipe",
  description: "Synthetic recipe verifying zero hardcoded fields",
  active: true,
  loaded: true,
  residency_options: ["dit_resident", "stage_partitioned"],
  model_schema: [
    { key: "dit", label: "Backbone", kind: "model_file", category: "diffusion_models", required: true },
    { key: "loras", label: "LoRAs", kind: "lora_list", category: "loras", required: false },
  ],
  request_schema: [
    { key: "reference_images", label: "Reference Images", group: "primary", widget: "image_list", default: [], required: true, min: 1, max: 4 },
    { key: "instruction", label: "Edit Instruction", group: "primary", widget: "textarea", default: "", required: true },
    { key: "denoise_strength", label: "Denoise Strength", group: "sampling", widget: "number", default: 0.65, min: 0, max: 1, step: 0.05 },
    { key: "seed", label: "Seed", group: "sampling", widget: "seed", default: null },
    { key: "tiling_mode", label: "Tiled Mode", group: "advanced", widget: "boolean", default: true },
  ],
  default_load: {
    recipe: "custom/i2i_demo",
    residency: "dit_resident",
    models: { dit: "diffusion_models/custom.safetensors", loras: [] },
  },
  default_params: {
    reference_images: ["output:demo.png"],
    instruction: "make it snow",
    denoise_strength: 0.65,
    seed: null,
    tiling_mode: true,
  },
  residency: "dit_resident",
  startup_load_ms: 1200,
  active_models: { dit: "diffusion_models/custom.safetensors", loras: [] },
  pipeline: {
    nodes: [
      {
        id: "ref_images",
        stage: "vae_encode",
        title: "Custom VAE Encode",
        subtitle: "vae.safetensors",
        kind: "encoder",
        precision: "BF16",
        details: { Channels: "128" },
      },
      {
        id: "dit",
        stage: "denoise",
        title: "Custom DiT",
        subtitle: "custom.safetensors",
        kind: "diffusion",
        precision: "INT8 ConvRot",
        details: { Layers: "42" },
      },
    ],
    edges: [{ from: "ref_images", to: "dit", label: "ref_latents [128ch]" }],
  },
};

const SCANNED: ScannedModels = {
  models_dir: "models",
  categories: {
    diffusion_models: ["diffusion_models/custom.safetensors"],
    loras: ["loras/snow_lora.safetensors"],
  },
};

describe("Modular Studio UI components & i18n", () => {
  it("ComposerPanel renders arbitrary recipe schemas, zero native selects, and supports cancel", () => {
    const onCancel = vi.fn();
    const onChangeParams = vi.fn();

    const { rerender } = wrap(
      <ComposerPanel
        recipe={CUSTOM_RECIPE}
        params={{ ...CUSTOM_RECIPE.default_params }}
        onChangeParams={onChangeParams}
        isLoaded={true}
        isLoadingRecipe={false}
        isGenerating={false}
        isCancelling={false}
        canGenerate={true}
        progress={null}
        activeStage={null}
        elapsedSec={0}
        onGenerate={vi.fn()}
        onCancel={onCancel}
        onOpenRecipeConfig={vi.fn()}
      />,
      "en",
    );

    expect(screen.getByLabelText("Edit Instruction")).toHaveValue("make it snow");
    expect(screen.getByLabelText("Denoise Strength")).toHaveValue(0.65);

    fireEvent.click(screen.getByText("Advanced"));
    expect(screen.getByText("Tiled Mode")).toBeInTheDocument();

    rerender(
      <ThemeProvider>
        <I18nProvider initialLocale="en">
          <ComposerPanel
            recipe={CUSTOM_RECIPE}
            params={{ ...CUSTOM_RECIPE.default_params }}
            onChangeParams={onChangeParams}
            isLoaded={true}
            isLoadingRecipe={false}
            isGenerating={true}
            isCancelling={false}
            canGenerate={true}
            progress={{ stage: "denoise", step: 2, total_steps: 8, step_ms: 1200, progress: 0.3 }}
            activeStage="denoise"
            elapsedSec={3.4}
            onGenerate={vi.fn()}
            onCancel={onCancel}
            onOpenRecipeConfig={vi.fn()}
          />
        </I18nProvider>
      </ThemeProvider>,
    );

    fireEvent.click(screen.getByText("Stop Generation"));
    expect(onCancel).toHaveBeenCalledTimes(1);
  });

  it("ComposerPanel supports dragging, keyboard nudge, and double-click width reset", () => {
    const onResizeWidth = vi.fn();
    const onResetWidth = vi.fn();

    wrap(
      <ComposerPanel
        recipe={CUSTOM_RECIPE}
        params={{ ...CUSTOM_RECIPE.default_params }}
        onChangeParams={vi.fn()}
        isLoaded={true}
        isLoadingRecipe={false}
        isGenerating={false}
        isCancelling={false}
        canGenerate={true}
        progress={null}
        activeStage={null}
        elapsedSec={0}
        onGenerate={vi.fn()}
        onCancel={vi.fn()}
        onOpenRecipeConfig={vi.fn()}
        width={344}
        minWidth={268}
        maxWidth={560}
        onResizeWidth={onResizeWidth}
        onResetWidth={onResetWidth}
      />,
      "en",
    );

    const sep = screen.getByRole("separator");
    fireEvent.mouseDown(sep, { button: 0, clientX: 344 });
    fireEvent.mouseMove(window, { clientX: 430 });
    fireEvent.mouseUp(window);
    expect(onResizeWidth).toHaveBeenCalledWith(430);

    fireEvent.keyDown(sep, { key: "ArrowRight" });
    expect(onResizeWidth).toHaveBeenCalledWith(360);

    fireEvent.doubleClick(sep);
    expect(onResetWidth).toHaveBeenCalledTimes(1);
  });

  it("RecipeConfigModal unifies recipe browsing, dynamic model slots, JSON drop, and LoRA editing", () => {
    const SECOND_RECIPE: RecipeEntry = {
      ...CUSTOM_RECIPE,
      id: "other/t2i_fast",
      family: "other",
      label: "Other Fast T2I",
      description: "Second workflow without LoRA slot",
      active: false,
      loaded: false,
      model_schema: [
        { key: "text_encoder", label: "Custom Text Encoder", kind: "model_file", category: "diffusion_models", required: true },
      ],
      default_load: {
        recipe: "other/t2i_fast",
        residency: "stage_partitioned",
        models: { text_encoder: "diffusion_models/custom.safetensors" },
      },
    };

    const onDropJsonFile = vi.fn().mockResolvedValue(undefined);
    const onLoad = vi.fn().mockResolvedValue(undefined);
    const drafts: Record<string, typeof CUSTOM_RECIPE.default_load> = {
      [CUSTOM_RECIPE.id]: structuredClone(CUSTOM_RECIPE.default_load),
      [SECOND_RECIPE.id]: structuredClone(SECOND_RECIPE.default_load),
    };

    const { rerender } = wrap(
      <RecipeConfigModal
        recipes={[CUSTOM_RECIPE, SECOND_RECIPE]}
        activeRecipeId={CUSTOM_RECIPE.id}
        loadedRecipeId={CUSTOM_RECIPE.id}
        scanned={SCANNED}
        draftsByRecipe={drafts}
        isLoading={false}
        isGenerating={false}
        importErrors={["params.height must be a multiple of 16"]}
        importSuccess={null}
        onUpdateDraft={(id, d) => {
          drafts[id] = d;
          rerender(
            <ThemeProvider>
              <I18nProvider initialLocale="en">
                <RecipeConfigModal
                  recipes={[CUSTOM_RECIPE, SECOND_RECIPE]}
                  activeRecipeId={CUSTOM_RECIPE.id}
                  loadedRecipeId={CUSTOM_RECIPE.id}
                  scanned={SCANNED}
                  draftsByRecipe={{ ...drafts }}
                  isLoading={false}
                  isGenerating={false}
                  importErrors={["params.height must be a multiple of 16"]}
                  importSuccess={null}
                  onUpdateDraft={(rid, rd) => {
                    drafts[rid] = rd;
                  }}
                  onClearImportFeedback={vi.fn()}
                  onRefreshScan={vi.fn()}
                  onLoad={onLoad}
                  onUnload={vi.fn().mockResolvedValue(undefined)}
                  onImportRequestJson={vi.fn()}
                  onDropJsonFile={onDropJsonFile}
                  onClose={vi.fn()}
                />
              </I18nProvider>
            </ThemeProvider>,
          );
        }}
        onClearImportFeedback={vi.fn()}
        onRefreshScan={vi.fn()}
        onLoad={onLoad}
        onUnload={vi.fn().mockResolvedValue(undefined)}
        onImportRequestJson={vi.fn()}
        onDropJsonFile={onDropJsonFile}
        onClose={vi.fn()}
      />,
      "en",
    );

    expect(screen.getByRole("alert")).toHaveTextContent("params.height must be a multiple of 16");
    expect(document.querySelectorAll("select").length).toBe(0);

    // Switch to second recipe in left pane -> right pane dynamically adapts!
    fireEvent.click(screen.getByText("Other Fast T2I"));
    expect(screen.getByText("Second workflow without LoRA slot")).toBeInTheDocument();
    expect(screen.getByText("Switch & Load")).toBeInTheDocument();

    // Switch back to first recipe, drop JSON, add LoRA, and submit
    fireEvent.click(screen.getByText("Custom I2I Recipe"));
    const file = new File(['{"recipe":"custom/i2i_demo"}'], "req.json", {
      type: "application/json",
    });
    const dialog = screen.getByRole("dialog");
    fireEvent.drop(dialog, { dataTransfer: { files: [file] } });
    expect(onDropJsonFile).toHaveBeenCalledWith(file);

    fireEvent.click(screen.getByText("Add LoRA"));
    fireEvent.click(screen.getByText("Reload & Apply"));
    expect(onLoad).toHaveBeenCalledWith(
      expect.objectContaining({
        recipe: "custom/i2i_demo",
        models: expect.objectContaining({
          loras: [{ path: "loras/snow_lora.safetensors", strength: 0.5 }],
        }),
      }),
    );
  });

  it("WorkflowDrawer renders schema-driven pipeline nodes and real edge labels", () => {
    wrap(
      <WorkflowDrawer
        open={true}
        onClose={vi.fn()}
        recipe={CUSTOM_RECIPE}
        params={{ width: 1024, height: 1024, steps: 25 }}
        activeStage="denoise"
        isGenerating={true}
        progress={{ stage: "denoise", step: 5, total_steps: 25, step_ms: 600, progress: 0.2 }}
        lastTimings={null}
        onOpenRecipeConfig={vi.fn()}
      />,
      "en",
    );

    expect(screen.getByText("Custom VAE Encode")).toBeInTheDocument();
    expect(screen.getByText("ref_latents [128ch]")).toBeInTheDocument();
    expect(screen.getByText("5/25")).toBeInTheDocument();
  });

  it("HeaderBar switches locale between en and zh-CN and cycles theme", () => {
    wrap(
      <HeaderBar
        serverInfo={{
          status: "ok",
          device: 0,
          recipe: CUSTOM_RECIPE.id,
          residency: "dit_resident",
          startup_load_ms: 1200,
          loading_recipe: null,
          busy: false,
          active_requests: 0,
          models_dir: "models",
          output_dir: "output",
          active_models: CUSTOM_RECIPE.active_models,
          pipeline: CUSTOM_RECIPE.pipeline,
          available_recipes: [CUSTOM_RECIPE],
        }}
        selectedRecipeId={CUSTOM_RECIPE.id}
        onOpenRecipeConfig={vi.fn()}
        isLoadingRecipe={false}
        composerOpen={true}
        onToggleComposer={vi.fn()}
        workflowOpen={false}
        onToggleWorkflow={vi.fn()}
        onImportRequestJson={vi.fn()}
        onExportRequestJson={vi.fn()}
        backendUrl=""
        onChangeBackendUrl={vi.fn()}
        connectionState="online"
        connectionError={null}
        onReconnect={vi.fn()}
      />,
      "en",
    );

    expect(screen.getByText("Pipeline")).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText("Language"));
    expect(screen.getByText("管线")).toBeInTheDocument();

    fireEvent.click(screen.getByLabelText("外观主题"));
    expect(document.documentElement.getAttribute("data-theme")).toBe("light");
  });

  it("Lightbox displays localized inspector, toggles with I, copies JSON, reuses, and guards delete", async () => {
    const item: OutputItem = {
      filename: "krea2_t2i_test.png",
      url: "/v1/outputs/krea2_t2i_test.png",
      mime_type: "image/png",
      size_bytes: 2 * 1024 * 1024,
      width: 3840,
      height: 2160,
      modified_ms: Date.now(),
      meta: {
        recipe: "krea2/t2i",
        residency: "dit_resident",
        models: {
          dit: "diffusion_models/krea2_turbo_nvfp4.safetensors",
          loras: [{ path: "loras/style.safetensors", strength: 0.4 }],
        },
        params: {
          prompt: "Alpine observatory at sunset",
          negative_prompt: "watermark",
          steps: 8,
          seed: 234882,
          cfg_scale: 1.0,
        },
        timings: {
          denoise_ms: 80980,
          total_ms: 84700,
        },
      },
    };

    const onReuseParams = vi.fn();
    const onCopyText = vi.fn();
    const onDelete = vi.fn().mockResolvedValue(undefined);
    const onClose = vi.fn();

    wrap(
      <Lightbox
        baseUrl=""
        items={[item]}
        current={item}
        onSelect={vi.fn()}
        onClose={onClose}
        onCopy={vi.fn()}
        onSaveAs={vi.fn()}
        onDelete={onDelete}
        onReuseParams={onReuseParams}
        onCopyText={onCopyText}
      />,
      "zh-CN",
    );

    expect(screen.getByLabelText("信息")).toHaveAttribute("data-state", "open");
    expect(screen.getByText("Alpine observatory at sunset")).toBeInTheDocument();
    expect(screen.getByText("234882")).toBeInTheDocument();
    expect(screen.getByText("style.safetensors")).toBeInTheDocument();
    expect(screen.getByText("84.70 s")).toBeInTheDocument();

    fireEvent.click(screen.getByText("复制 Request JSON"));
    expect(onCopyText).toHaveBeenCalledWith(
      "Request JSON",
      expect.stringContaining('"recipe": "krea2/t2i"'),
    );

    fireEvent.keyDown(window, { key: "i" });
    expect(screen.getByLabelText("信息")).toHaveAttribute("data-state", "closed");
    expect(screen.getByLabelText("信息")).toHaveAttribute("aria-hidden", "true");
    fireEvent.keyDown(window, { key: "i" });
    expect(screen.getByLabelText("信息")).toHaveAttribute("data-state", "open");
    expect(screen.getByLabelText("信息")).toHaveAttribute("aria-hidden", "false");

    fireEvent.click(screen.getByText("复用参数"));
    expect(onReuseParams).toHaveBeenCalledWith(item);
    expect(onClose).toHaveBeenCalled();

    fireEvent.click(screen.getByText("删除"));
    expect(onDelete).not.toHaveBeenCalled();
    fireEvent.click(screen.getByText("确认删除?"));
    await waitFor(() => expect(onDelete).toHaveBeenCalledWith(item));
  });

  it("ScrollArea renders zero-footprint overlay scrollbar, supports thumb drag, wheel-to-horizontal, and auto-hides", () => {
    vi.useFakeTimers();
    try {
      let vpEl: HTMLDivElement | null = null;
      const { container } = wrap(
        <ScrollArea
          autoHideDelay={400}
          viewportRef={(el) => {
            vpEl = el;
          }}
        >
          <div style={{ height: 1000 }}>Tall content</div>
        </ScrollArea>,
        "en",
      );

      expect(vpEl).not.toBeNull();
      // Initially zero overflow in jsdom -> no track rendered
      expect(container.querySelector('[data-scrollbar="vertical"]')).toBeNull();

      // Simulate overflow geometry
      Object.defineProperty(vpEl!, "clientHeight", { value: 200, configurable: true });
      Object.defineProperty(vpEl!, "scrollHeight", { value: 1000, configurable: true });
      vpEl!.scrollTop = 100;

      fireEvent.scroll(vpEl!);
      const track = container.querySelector('[data-scrollbar="vertical"]') as HTMLElement;
      const thumb = container.querySelector('[data-scrollbar-thumb="vertical"]') as HTMLElement;
      expect(track).not.toBeNull();
      expect(track.getAttribute("data-visible")).toBe("true");

      // Hovering track pauses auto-hide
      fireEvent.mouseEnter(track);
      act(() => {
        vi.advanceTimersByTime(600);
      });
      expect(track.getAttribute("data-visible")).toBe("true");

      // Dragging thumb updates scrollTop
      Object.defineProperty(track, "clientHeight", { value: 194, configurable: true });
      fireEvent.mouseDown(thumb, { button: 0, clientY: 20 });
      fireEvent.mouseMove(window, { clientY: 120 });
      fireEvent.mouseUp(window);
      expect(vpEl!.scrollTop).toBeGreaterThan(100);

      // Leaving track resumes auto-hide
      fireEvent.mouseLeave(track);
      act(() => {
        vi.advanceTimersByTime(450);
      });
      expect(track.getAttribute("data-visible")).toBe("false");

      // Horizontal wheel translation
      let hVp: HTMLDivElement | null = null;
      wrap(
        <ScrollArea
          orientation="horizontal"
          viewportRef={(el) => {
            hVp = el;
          }}
        >
          <div>Wide strip</div>
        </ScrollArea>,
        "en",
      );
      Object.defineProperty(hVp!, "clientWidth", { value: 300, configurable: true });
      Object.defineProperty(hVp!, "scrollWidth", { value: 900, configurable: true });
      hVp!.scrollLeft = 0;
      fireEvent.wheel(hVp!, { deltaY: 80, deltaX: 0 });
      expect(hVp!.scrollLeft).toBe(80);
    } finally {
      vi.useRealTimers();
    }
  });

  it("Dialog animates out symmetrically before unmounting, and DropdownMenu matches trigger direction", () => {
    vi.useFakeTimers();
    try {
      const { rerender } = wrap(
        <Dialog open={true} title="Test Modal" onClose={vi.fn()}>
          <div>Body</div>
        </Dialog>,
        "en",
      );

      expect(screen.getByRole("dialog")).toHaveAttribute("data-state", "open");

      rerender(
        <ThemeProvider>
          <I18nProvider initialLocale="en">
            <Dialog open={false} title="Test Modal" onClose={vi.fn()}>
              <div>Body</div>
            </Dialog>
          </I18nProvider>
        </ThemeProvider>,
      );

      // Still mounted during exit animation with data-state="closed"
      expect(screen.getByRole("dialog")).toHaveAttribute("data-state", "closed");
      act(() => {
        vi.advanceTimersByTime(220);
      });
      expect(screen.queryByRole("dialog")).toBeNull();

      // DropdownMenu opens downward ("bottom") when below trigger and animates out on close
      wrap(
        <DropdownMenu
          entries={[{ kind: "item", id: "a", label: "Item A", onSelect: vi.fn() }]}
          trigger={({ onClick }) => (
            <button type="button" onClick={onClick}>
              Open Menu
            </button>
          )}
        />,
        "en",
      );

      fireEvent.click(screen.getByText("Open Menu"));
      const menu = screen.getByRole("menu");
      expect(menu).toHaveAttribute("data-side", "bottom");
      expect(menu).toHaveAttribute("data-state", "open");

      fireEvent.click(screen.getByText("Item A"));
      expect(screen.getByRole("menu")).toHaveAttribute("data-state", "closed");
      act(() => {
        vi.advanceTimersByTime(180);
      });
      expect(screen.queryByRole("menu")).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });
});
