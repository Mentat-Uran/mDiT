import { useCallback, useEffect, useRef, useState } from "react";
import type {
  LoadRecipePayload,
  MditRequestDocument,
  OutputItem,
  RecipeEntry,
  ScannedModels,
  ServerInfo,
  SseProgressEvent,
} from "./api";
import {
  cancelAllRequests,
  cancelRequest,
  deleteOutput,
  fetchOutputs,
  fetchScannedModels,
  fetchServerInfo,
  generateStream,
  loadRecipe,
  loadSavedBackendUrl,
  resolveApiUrl,
  saveBackendUrl,
  unloadRecipe,
} from "./api";
import { CanvasStage } from "./components/CanvasStage";
import { ComposerPanel } from "./components/ComposerPanel";
import { HeaderBar } from "./components/HeaderBar";
import { Lightbox } from "./components/Lightbox";
import { RecipeConfigModal } from "./components/RecipeConfigModal";
import { WorkflowDrawer } from "./components/WorkflowDrawer";
import { useI18n } from "./i18n";
import { copyImageToClipboard, saveImageAs } from "./imageActions";
import { validateRequestJsonText } from "./requestValidation";
import { ToastStack, type ToastMessage } from "./ui";
import styles from "./App.module.scss";

const COMPOSER_WIDTH_KEY = "mdit_composer_width";
const DEFAULT_COMPOSER_WIDTH = 344;
const MIN_COMPOSER_WIDTH = 268;
const MAX_COMPOSER_WIDTH = 560;

function loadSavedComposerWidth(): number {
  try {
    const raw = Number(localStorage.getItem(COMPOSER_WIDTH_KEY));
    if (Number.isFinite(raw) && raw >= MIN_COMPOSER_WIDTH && raw <= MAX_COMPOSER_WIDTH) {
      return Math.round(raw);
    }
  } catch {
    // ignore
  }
  return DEFAULT_COMPOSER_WIDTH;
}

export function App() {
  const { locale, messages, fmt, residencyLabel } = useI18n();

  const [backendUrl, setBackendUrl] = useState<string>(() => loadSavedBackendUrl());
  const [connectionState, setConnectionState] = useState<
    "connecting" | "online" | "offline"
  >("connecting");
  const [connectionError, setConnectionError] = useState<string | null>(null);
  const [serverInfo, setServerInfo] = useState<ServerInfo | null>(null);
  const [scannedModels, setScannedModels] = useState<ScannedModels | null>(null);

  const [selectedRecipeId, setSelectedRecipeId] = useState<string>("");
  const [paramsByRecipe, setParamsByRecipe] = useState<
    Record<string, Record<string, unknown>>
  >({});
  const [loadDraftByRecipe, setLoadDraftByRecipe] = useState<
    Record<string, LoadRecipePayload>
  >({});

  const [composerOpen, setComposerOpen] = useState(true);
  const [composerWidth, setComposerWidth] = useState<number>(loadSavedComposerWidth);
  const [viewportWidth, setViewportWidth] = useState<number>(() =>
    typeof window !== "undefined" ? window.innerWidth : 1440,
  );
  const [workflowOpen, setWorkflowOpen] = useState(false);
  const [configModalOpen, setConfigModalOpen] = useState(false);
  const [isLoadingRecipe, setIsLoadingRecipe] = useState(false);
  const [importErrors, setImportErrors] = useState<string[]>([]);
  const [importSuccess, setImportSuccess] = useState<string | null>(null);
  const [globalDragOver, setGlobalDragOver] = useState(false);

  const [outputs, setOutputs] = useState<OutputItem[]>([]);
  const [selectedFilename, setSelectedFilename] = useState<string | null>(null);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const [lightboxMounted, setLightboxMounted] = useState(false);

  const [isGenerating, setIsGenerating] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [activeRequestId, setActiveRequestId] = useState<string | null>(null);
  const [activeStage, setActiveStage] = useState<string | null>(null);
  const [progress, setProgress] = useState<SseProgressEvent | null>(null);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [lastTimings, setLastTimings] = useState<Record<string, number> | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const importInputRef = useRef<HTMLInputElement>(null);
  const canvasImageRef = useRef<HTMLImageElement | null>(null);

  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const toastSeq = useRef(0);

  const pushToast = useCallback((kind: ToastMessage["kind"], text: string) => {
    const id = ++toastSeq.current;
    setToasts((prev) => [...prev, { id, kind, text, closing: false }]);
    window.setTimeout(() => {
      setToasts((prev) =>
        prev.map((t) => (t.id === id ? { ...t, closing: true } : t)),
      );
    }, 3400);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3620);
  }, []);

  const hydrateFromServerInfo = useCallback((info: ServerInfo) => {
    setServerInfo(info);
    setSelectedRecipeId((prev) => {
      if (info.recipe) return info.recipe;
      if (prev && info.available_recipes.some((r) => r.id === prev)) return prev;
      return info.available_recipes[0]?.id ?? "";
    });
    setParamsByRecipe((prev) => {
      const next = { ...prev };
      for (const r of info.available_recipes) {
        if (!next[r.id]) {
          next[r.id] = structuredClone(r.default_params || {});
        }
      }
      return next;
    });
    setLoadDraftByRecipe((prev) => {
      const next = { ...prev };
      for (const r of info.available_recipes) {
        if (r.loaded && r.active_models) {
          next[r.id] = {
            recipe: r.id,
            residency: r.residency || r.default_load.residency,
            models: structuredClone(r.active_models),
          };
        } else if (!next[r.id]) {
          next[r.id] = structuredClone(r.default_load);
        }
      }
      return next;
    });
  }, []);

  const loadOutputs = useCallback(
    async (url: string, selectFilename?: string) => {
      try {
        const res = await fetchOutputs(url);
        setOutputs(res.items);
        if (selectFilename) {
          setSelectedFilename(selectFilename);
        } else {
          setSelectedFilename((prev) => {
            if (prev && res.items.some((i) => i.filename === prev)) return prev;
            return res.items[0]?.filename ?? null;
          });
        }
      } catch (err) {
        console.error(err);
      }
    },
    [],
  );

  const refreshModelsScan = useCallback(async (url: string) => {
    try {
      const scan = await fetchScannedModels(url);
      setScannedModels(scan);
    } catch (err) {
      console.error(err);
    }
  }, []);

  const connect = useCallback(
    async (url: string) => {
      setConnectionState("connecting");
      setConnectionError(null);
      try {
        const info = await fetchServerInfo(url);
        hydrateFromServerInfo(info);
        setConnectionState("online");
        await Promise.all([loadOutputs(url), refreshModelsScan(url)]);
      } catch (err) {
        setConnectionState("offline");
        setConnectionError(err instanceof Error ? err.message : String(err));
      }
    },
    [hydrateFromServerInfo, loadOutputs, refreshModelsScan],
  );

  useEffect(() => {
    void connect(backendUrl);
  }, [backendUrl, connect]);

  useEffect(() => {
    const onResize = () => setViewportWidth(window.innerWidth);
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const maxComposerWidth = Math.max(
    MIN_COMPOSER_WIDTH,
    Math.min(MAX_COMPOSER_WIDTH, Math.floor(viewportWidth * 0.55)),
  );
  const effectiveComposerWidth = Math.max(
    MIN_COMPOSER_WIDTH,
    Math.min(maxComposerWidth, composerWidth),
  );

  const handleResizeComposer = useCallback((nextWidth: number) => {
    setComposerWidth(nextWidth);
    try {
      localStorage.setItem(COMPOSER_WIDTH_KEY, String(nextWidth));
    } catch {
      // ignore
    }
  }, []);

  const handleResetComposerWidth = useCallback(() => {
    setComposerWidth(DEFAULT_COMPOSER_WIDTH);
    try {
      localStorage.removeItem(COMPOSER_WIDTH_KEY);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    if (!isGenerating) return;
    const startedAt = Date.now();
    setElapsedSec(0);
    const id = window.setInterval(() => {
      setElapsedSec((Date.now() - startedAt) / 1000);
    }, 150);
    return () => window.clearInterval(id);
  }, [isGenerating]);

  const selectedRecipe: RecipeEntry | null =
    serverInfo?.available_recipes.find((r) => r.id === selectedRecipeId) ??
    serverInfo?.available_recipes[0] ??
    null;

  const isSelectedLoaded = Boolean(
    selectedRecipe && serverInfo?.recipe === selectedRecipe.id,
  );

  const currentParams: Record<string, unknown> = selectedRecipe
    ? paramsByRecipe[selectedRecipe.id] ?? selectedRecipe.default_params ?? {}
    : {};

  const currentLoadDraft: LoadRecipePayload | null = selectedRecipe
    ? loadDraftByRecipe[selectedRecipe.id] ?? selectedRecipe.default_load
    : null;

  const selectedItem =
    outputs.find((item) => item.filename === selectedFilename) ?? outputs[0] ?? null;

  const handleChangeBackendUrl = (next: string) => {
    setBackendUrl(saveBackendUrl(next));
  };

  const interruptActiveGeneration = useCallback(async () => {
    if (!isGenerating) return;
    setIsCancelling(true);
    try {
      if (activeRequestId) await cancelRequest(backendUrl, activeRequestId);
      else await cancelAllRequests(backendUrl);
    } catch {
      // fallback to aborting stream
    }
    abortRef.current?.abort();
  }, [activeRequestId, backendUrl, isGenerating]);

  const handleLoadRecipe = async (payload: LoadRecipePayload) => {
    setIsLoadingRecipe(true);
    if (isGenerating) {
      pushToast("info", messages.toasts.switchingRecipe);
      await interruptActiveGeneration();
    }
    try {
      const info = await loadRecipe(backendUrl, payload);
      setSelectedRecipeId(payload.recipe);
      setLoadDraftByRecipe((prev) => ({ ...prev, [payload.recipe]: payload }));
      hydrateFromServerInfo(info);
      setConfigModalOpen(false);
      pushToast(
        "success",
        fmt(messages.toasts.loadedRecipe, {
          recipe: payload.recipe,
          sec: (info.startup_load_ms / 1000).toFixed(2),
        }),
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : messages.toasts.loadFailed);
    } finally {
      setIsLoadingRecipe(false);
    }
  };

  const handleUnloadRecipe = async () => {
    setIsLoadingRecipe(true);
    if (isGenerating) await interruptActiveGeneration();
    try {
      const info = await unloadRecipe(backendUrl);
      hydrateFromServerInfo(info);
      setConfigModalOpen(false);
      pushToast("info", messages.toasts.unloadedRecipe);
    } catch (err) {
      pushToast(
        "error",
        err instanceof Error ? err.message : messages.toasts.unloadFailed,
      );
    } finally {
      setIsLoadingRecipe(false);
    }
  };

  const handleGenerate = async () => {
    if (!selectedRecipe || !isSelectedLoaded || isGenerating || connectionState !== "online") {
      return;
    }

    const controller = new AbortController();
    abortRef.current = controller;
    setIsGenerating(true);
    setIsCancelling(false);
    setActiveRequestId(null);
    setActiveStage("accepted");
    setProgress(null);

    try {
      const { result, cancelled } = await generateStream(
        backendUrl,
        selectedRecipe.id,
        currentParams,
        {
          onAccepted: (reqId) => setActiveRequestId(reqId),
          onQueued: () => setActiveStage("queued"),
          onStarted: () => setActiveStage("started"),
          onProgress: (ev) => {
            setActiveStage(ev.stage);
            setProgress(ev);
          },
          onCancelled: () => pushToast("info", messages.toasts.generationCancelled),
        },
        controller.signal,
      );

      if (result && !cancelled) {
        setLastTimings(result.timings);
        await loadOutputs(backendUrl, result.filename);
        const totalSec = ((result.timings.total_ms ?? 0) / 1000).toFixed(2);
        pushToast(
          "success",
          fmt(messages.toasts.generationDone, {
            width: result.width,
            height: result.height,
            sec: totalSec,
          }),
        );
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        pushToast("info", messages.toasts.generationAborted);
      } else {
        pushToast(
          "error",
          err instanceof Error ? err.message : messages.toasts.generationFailed,
        );
      }
    } finally {
      abortRef.current = null;
      setIsGenerating(false);
      setIsCancelling(false);
      setActiveRequestId(null);
      setActiveStage(null);
    }
  };

  const handleCancelGenerate = async () => {
    if (!isGenerating || isCancelling) return;
    setIsCancelling(true);
    try {
      if (activeRequestId) await cancelRequest(backendUrl, activeRequestId);
      else await cancelAllRequests(backendUrl);
    } catch {
      abortRef.current?.abort();
    }
  };

  const processImportedJsonFile = useCallback(
    async (file: File) => {
      setImportErrors([]);
      setImportSuccess(null);

      const lowerName = file.name.toLowerCase();
      if (!lowerName.endsWith(".json") && file.type && !file.type.includes("json")) {
        const msg = fmt(messages.toasts.unsupportedFile, { name: file.name });
        setImportErrors([msg]);
        setConfigModalOpen(true);
        pushToast("error", msg);
        return;
      }

      if (file.size > 4 * 1024 * 1024) {
        const msg = fmt(messages.toasts.fileTooLarge, { name: file.name });
        setImportErrors([msg]);
        setConfigModalOpen(true);
        pushToast("error", msg);
        return;
      }

      let rawText: string;
      try {
        rawText = await file.text();
      } catch (err) {
        const msg = fmt(messages.toasts.fileReadFailed, {
          error: err instanceof Error ? err.message : String(err),
        });
        setImportErrors([msg]);
        setConfigModalOpen(true);
        pushToast("error", msg);
        return;
      }

      const recipes = serverInfo?.available_recipes ?? [];
      if (recipes.length === 0) {
        setImportErrors([messages.toasts.notConnected]);
        setConfigModalOpen(true);
        pushToast("error", messages.toasts.notConnected);
        return;
      }

      const outcome = validateRequestJsonText(rawText, recipes, scannedModels, locale);
      if (!outcome.ok || !outcome.recipe || !outcome.loadPayload || !outcome.params) {
        setImportErrors(outcome.errors);
        setConfigModalOpen(true);
        pushToast(
          "error",
          fmt(messages.toasts.validationFailedCount, { count: outcome.errors.length }),
        );
        return;
      }

      const targetRecipe = outcome.recipe;
      if (isGenerating && targetRecipe.id !== selectedRecipeId) {
        await interruptActiveGeneration();
      }
      setSelectedRecipeId(targetRecipe.id);
      setParamsByRecipe((prev) => ({
        ...prev,
        [targetRecipe.id]: outcome.params!,
      }));
      setLoadDraftByRecipe((prev) => ({
        ...prev,
        [targetRecipe.id]: outcome.loadPayload!,
      }));

      const lorasCount = Array.isArray(outcome.loadPayload.models?.loras)
        ? (outcome.loadPayload.models.loras as unknown[]).length
        : 0;
      setImportSuccess(
        fmt(messages.toasts.importSuccessSummary, {
          name: file.name,
          recipe: targetRecipe.id,
          residency: residencyLabel(outcome.loadPayload.residency),
          loras: lorasCount,
        }),
      );
      setConfigModalOpen(true);
      pushToast("success", fmt(messages.toasts.importSuccessToast, { name: file.name }));
    },
    [
      fmt,
      interruptActiveGeneration,
      isGenerating,
      locale,
      messages.toasts,
      pushToast,
      residencyLabel,
      scannedModels,
      selectedRecipeId,
      serverInfo,
    ],
  );

  const handleExportRequestJson = () => {
    if (!selectedRecipe) return;
    const loadCfg = currentLoadDraft ?? selectedRecipe.default_load;
    const doc: MditRequestDocument = {
      recipe: selectedRecipe.id,
      residency: loadCfg.residency,
      models: loadCfg.models,
      params: currentParams,
    };
    const blob = new Blob([JSON.stringify(doc, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${selectedRecipe.id.replace("/", "_")}_request.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    pushToast("success", messages.toasts.exportedJson);
  };

  const handleCopy = async (item: OutputItem) => {
    try {
      await copyImageToClipboard(resolveApiUrl(backendUrl, item.url), locale);
      pushToast("success", messages.toasts.copiedImage);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : messages.toasts.copyFailed);
    }
  };

  const handleSaveAs = async (item: OutputItem) => {
    try {
      const status = await saveImageAs(
        resolveApiUrl(backendUrl, item.url),
        item.filename,
        item.mime_type,
        locale,
      );
      if (status === "saved") {
        pushToast("success", fmt(messages.toasts.savedImage, { filename: item.filename }));
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : messages.toasts.saveFailed);
    }
  };

  const handleDelete = async (item: OutputItem) => {
    try {
      await deleteOutput(backendUrl, item.filename);
      setOutputs((prev) => {
        const idx = prev.findIndex((x) => x.filename === item.filename);
        const nextList = prev.filter((x) => x.filename !== item.filename);
        if (selectedFilename === item.filename) {
          const fallback = nextList[idx] ?? nextList[idx - 1] ?? null;
          setSelectedFilename(fallback ? fallback.filename : null);
          if (!fallback) setLightboxOpen(false);
        }
        return nextList;
      });
      pushToast("info", fmt(messages.toasts.deletedImage, { filename: item.filename }));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : messages.toasts.deleteFailed);
    }
  };

  const handleReuseParams = (item: OutputItem) => {
    const m = item.meta;
    if (!m?.params) return;
    const targetId = m.recipe || selectedRecipeId;
    const match = serverInfo?.available_recipes.find((r) => r.id === targetId);
    if (match) {
      setSelectedRecipeId(match.id);
      setParamsByRecipe((prev) => ({
        ...prev,
        [match.id]: {
          ...structuredClone(match.default_params || {}),
          ...structuredClone(m.params || {}),
        },
      }));
      setComposerOpen(true);
      pushToast("info", fmt(messages.toasts.reusedParams, { filename: item.filename }));
    }
  };

  const handleCopyText = (label: string, text: string) => {
    if (navigator.clipboard?.writeText) {
      void navigator.clipboard
        .writeText(text)
        .then(() => pushToast("success", fmt(messages.toasts.copiedItem, { label })))
        .catch(() => pushToast("error", fmt(messages.toasts.copyItemFailed, { label })));
    } else {
      pushToast("error", messages.toasts.clipboardUnsupported);
    }
  };

  return (
    <div
      className={styles.shell}
      onDragOver={(e) => {
        if (configModalOpen) return;
        e.preventDefault();
        if (!globalDragOver) setGlobalDragOver(true);
      }}
      onDragLeave={(e) => {
        if (configModalOpen) return;
        const related = e.relatedTarget as Node | null;
        if (!related || !e.currentTarget.contains(related)) setGlobalDragOver(false);
      }}
      onDrop={(e) => {
        if (configModalOpen) return;
        e.preventDefault();
        setGlobalDragOver(false);
        const file = e.dataTransfer.files?.[0];
        if (file) void processImportedJsonFile(file);
      }}
    >
      {globalDragOver && !configModalOpen && (
        <div className={styles.dropOverlay} aria-hidden="true">
          <div className={styles.dropBox}>
            <strong>{messages.toasts.dropOverlayTitle}</strong>
            <span>{messages.toasts.dropOverlaySubtitle}</span>
          </div>
        </div>
      )}

      <input
        ref={importInputRef}
        type="file"
        accept=".json,application/json"
        style={{ display: "none" }}
        onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = "";
          if (file) void processImportedJsonFile(file);
        }}
      />

      <HeaderBar
        serverInfo={serverInfo}
        selectedRecipeId={selectedRecipeId}
        onOpenRecipeConfig={() => {
          void refreshModelsScan(backendUrl);
          setConfigModalOpen(true);
        }}
        isLoadingRecipe={isLoadingRecipe || Boolean(serverInfo?.loading_recipe)}
        composerOpen={composerOpen}
        onToggleComposer={() => setComposerOpen((v) => !v)}
        workflowOpen={workflowOpen}
        onToggleWorkflow={() => setWorkflowOpen((v) => !v)}
        onImportRequestJson={() => importInputRef.current?.click()}
        onExportRequestJson={handleExportRequestJson}
        backendUrl={backendUrl}
        onChangeBackendUrl={handleChangeBackendUrl}
        connectionState={connectionState}
        connectionError={connectionError}
        onReconnect={() => void connect(backendUrl)}
      />

      <main className={styles.workspace}>
        <ComposerPanel
          open={composerOpen}
          recipe={selectedRecipe}
          params={currentParams}
          onChangeParams={(next) => {
            if (!selectedRecipe) return;
            setParamsByRecipe((prev) => ({ ...prev, [selectedRecipe.id]: next }));
          }}
          baseUrl={backendUrl}
          outputs={outputs}
          isLoaded={isSelectedLoaded}
          isLoadingRecipe={isLoadingRecipe}
          isGenerating={isGenerating}
          isCancelling={isCancelling}
          canGenerate={connectionState === "online"}
          progress={progress}
          activeStage={activeStage}
          elapsedSec={elapsedSec}
          onGenerate={() => void handleGenerate()}
          onCancel={() => void handleCancelGenerate()}
          onOpenRecipeConfig={() => {
            void refreshModelsScan(backendUrl);
            setConfigModalOpen(true);
          }}
          width={effectiveComposerWidth}
          minWidth={MIN_COMPOSER_WIDTH}
          maxWidth={maxComposerWidth}
          onResizeWidth={handleResizeComposer}
          onResetWidth={handleResetComposerWidth}
        />

        <CanvasStage
          baseUrl={backendUrl}
          items={outputs}
          selected={selectedItem}
          isGenerating={isGenerating}
          hideImage={lightboxOpen || lightboxMounted}
          imageRef={canvasImageRef}
          onSelect={(item) => setSelectedFilename(item.filename)}
          onRefresh={() => void loadOutputs(backendUrl)}
          onZoom={() => selectedItem && setLightboxOpen(true)}
          onCopy={(item) => void handleCopy(item)}
          onSaveAs={(item) => void handleSaveAs(item)}
          onDelete={handleDelete}
          onReuseParams={handleReuseParams}
          onCopyText={handleCopyText}
        />
      </main>

      <WorkflowDrawer
        open={workflowOpen}
        onClose={() => setWorkflowOpen(false)}
        recipe={selectedRecipe}
        params={currentParams}
        activeStage={activeStage}
        isGenerating={isGenerating}
        progress={progress}
        lastTimings={lastTimings ?? selectedItem?.meta?.timings ?? null}
        onOpenRecipeConfig={() => {
          void refreshModelsScan(backendUrl);
          setConfigModalOpen(true);
        }}
      />

      {(serverInfo?.available_recipes.length ?? 0) > 0 && (
        <RecipeConfigModal
          open={configModalOpen}
          recipes={serverInfo!.available_recipes}
          activeRecipeId={selectedRecipeId}
          loadedRecipeId={serverInfo?.recipe ?? null}
          scanned={scannedModels}
          draftsByRecipe={loadDraftByRecipe}
          isLoading={isLoadingRecipe}
          isGenerating={isGenerating}
          importErrors={importErrors}
          importSuccess={importSuccess}
          onUpdateDraft={(recipeId, draft) =>
            setLoadDraftByRecipe((prev) => ({ ...prev, [recipeId]: draft }))
          }
          onClearImportFeedback={() => {
            setImportErrors([]);
            setImportSuccess(null);
          }}
          onRefreshScan={() => void refreshModelsScan(backendUrl)}
          onLoad={handleLoadRecipe}
          onUnload={handleUnloadRecipe}
          onImportRequestJson={() => importInputRef.current?.click()}
          onDropJsonFile={processImportedJsonFile}
          onClose={() => {
            setImportErrors([]);
            setImportSuccess(null);
            setConfigModalOpen(false);
          }}
        />
      )}

      <Lightbox
        open={lightboxOpen && Boolean(selectedItem)}
        baseUrl={backendUrl}
        items={outputs}
        current={selectedItem}
        getAnchorRect={() => canvasImageRef.current?.getBoundingClientRect() ?? null}
        onMountedChange={setLightboxMounted}
        onSelect={(item) => setSelectedFilename(item.filename)}
        onClose={() => setLightboxOpen(false)}
        onCopy={(item) => void handleCopy(item)}
        onSaveAs={(item) => void handleSaveAs(item)}
        onDelete={handleDelete}
        onReuseParams={handleReuseParams}
        onCopyText={handleCopyText}
      />

      <ToastStack items={toasts} />
    </div>
  );
}
