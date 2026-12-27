import { useCallback, useEffect, useRef, useState } from "react";
import type {
  ConnectionState,
  GenerateProgressEvent,
  MditClient,
  RecipeEntry,
} from "../client";
import { useI18n } from "../i18n";
import type { PushToast } from "./useToasts";

export interface UseGenerationOptions {
  client: MditClient;
  connectionState: ConnectionState;
  selectedRecipe: RecipeEntry | null;
  isSelectedLoaded: boolean;
  currentParams: Record<string, unknown>;
  batchCount: number;
  batchSize: number;
  onBatchCompleted?: (firstFilename?: string) => void;
  onGenerated: (filename?: string) => Promise<void>;
  pushToast: PushToast;
}

export function useGeneration({
  client,
  connectionState,
  selectedRecipe,
  isSelectedLoaded,
  currentParams,
  batchCount,
  batchSize,
  onBatchCompleted,
  onGenerated,
  pushToast,
}: UseGenerationOptions) {
  const { messages, fmt } = useI18n();
  const [isGenerating, setIsGenerating] = useState(false);
  const [isCancelling, setIsCancelling] = useState(false);
  const [activeRequestId, setActiveRequestId] = useState<string | null>(null);
  const [activeStage, setActiveStage] = useState<string | null>(null);
  const [progress, setProgress] = useState<GenerateProgressEvent | null>(null);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [lastTimings, setLastTimings] = useState<Record<string, number> | null>(null);
  const [generationError, setGenerationError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!isGenerating) return;
    const startedAt = Date.now();
    setElapsedSec(0);
    const id = window.setInterval(() => {
      setElapsedSec((Date.now() - startedAt) / 1000);
    }, 150);
    return () => window.clearInterval(id);
  }, [isGenerating]);

  const interrupt = useCallback(async () => {
    if (!isGenerating) return;
    setIsCancelling(true);
    try {
      if (activeRequestId) await client.cancelRequest(activeRequestId);
      else await client.cancelAll();
    } catch {
      // fallback to aborting stream
    }
    abortRef.current?.abort();
  }, [activeRequestId, client, isGenerating]);

  const cancel = async () => {
    if (!isGenerating || isCancelling) return;
    setIsCancelling(true);
    try {
      if (activeRequestId) await client.cancelRequest(activeRequestId);
      else await client.cancelAll();
    } catch {
      abortRef.current?.abort();
    }
  };

  const generate = async () => {
    if (!selectedRecipe || !isSelectedLoaded || isGenerating || connectionState !== "online") {
      return;
    }

    const controller = new AbortController();
    abortRef.current = controller;
    setGenerationError(null);
    setIsGenerating(true);
    setIsCancelling(false);
    setActiveRequestId(null);
    setActiveStage("accepted");
    setProgress(null);

    try {
      const safeBatchCount = Math.max(1, Math.min(64, Math.round(batchCount || 1)));
      const safeBatchSize = Math.max(1, Math.min(16, Math.round(batchSize || 1)));
      let focusedFirstBatch = false;
      const { result, cancelled } = await client.generateStream(
        {
          recipe: selectedRecipe.id,
          params: currentParams,
          batch_count: safeBatchCount,
          batch_size: safeBatchSize,
        },
        {
          onAccepted: (reqId) => setActiveRequestId(reqId),
          onQueued: () => setActiveStage("queued"),
          onStarted: () => setActiveStage("started"),
          onProgress: (ev) => {
            setActiveStage(ev.stage);
            setProgress(ev);
          },
          onBatchCompleted: (ev) => {
            if (ev.batch_index === 0 && ev.first_filename) {
              focusedFirstBatch = true;
              onBatchCompleted?.(ev.first_filename);
            }
          },
          onCancelled: () => pushToast("info", messages.toasts.generationCancelled),
        },
        controller.signal,
      );

      if (result && !cancelled) {
        setLastTimings(result.timings);
        await onGenerated(focusedFirstBatch ? undefined : result.filename);
        const totalImages = result.total_images ?? 1;
        const totalSec = ((result.timings.total_ms ?? 0) / 1000).toFixed(2);
        if (totalImages > 1) {
          pushToast(
            "success",
            fmt(messages.toasts.generationDoneBatch, {
              count: totalImages,
              width: result.width,
              height: result.height,
            }),
          );
        } else {
          pushToast(
            "success",
            fmt(messages.toasts.generationDone, {
              width: result.width,
              height: result.height,
              sec: totalSec,
            }),
          );
        }
      }
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        pushToast("info", messages.toasts.generationAborted);
      } else {
        const msg = err instanceof Error ? err.message : messages.toasts.generationFailed;
        setGenerationError(msg);
        pushToast("error", msg);
      }
    } finally {
      abortRef.current = null;
      setIsGenerating(false);
      setIsCancelling(false);
      setActiveRequestId(null);
      setActiveStage(null);
    }
  };

  return {
    isGenerating,
    isCancelling,
    activeStage,
    progress,
    elapsedSec,
    lastTimings,
    generationError,
    setGenerationError,
    generate,
    cancel,
    interrupt,
  };
}
