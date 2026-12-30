import { useCallback, useEffect, useRef, useState } from "react";
import {
  MditApiError,
  type ActiveJobInfo,
  type ConnectionState,
  type GenerateProgressEvent,
  type MditClient,
  type RecipeEntry,
  type StreamCallbacks,
  type StreamOutcome,
} from "../client";
import {
  clearActiveGenerationSession,
  loadActiveGenerationSession,
  saveActiveGenerationSession,
} from "../draftStorage";
import { useI18n } from "../i18n";
import type { PushToast } from "./useToasts";

export interface UseGenerationOptions {
  client: MditClient;
  backendUrl: string;
  connectionState: ConnectionState;
  activeServerJob: ActiveJobInfo | null;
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
  backendUrl,
  connectionState,
  activeServerJob,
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
  const [resumeNonce, setResumeNonce] = useState(0);

  const abortRef = useRef<AbortController | null>(null);
  const startedAtMsRef = useRef<number>(Date.now());
  const streamActiveRef = useRef(false);
  const pendingResumeIdRef = useRef<string | null>(null);
  const activeRequestIdRef = useRef<string | null>(null);
  activeRequestIdRef.current = activeRequestId;
  const settledRequestIdsRef = useRef<Set<string>>(new Set());
  const onBatchCompletedRef = useRef(onBatchCompleted);
  onBatchCompletedRef.current = onBatchCompleted;
  const onGeneratedRef = useRef(onGenerated);
  onGeneratedRef.current = onGenerated;

  const markRequestSettled = useCallback((id?: string | null): boolean => {
    if (!id) return false;
    const set = settledRequestIdsRef.current;
    if (set.has(id)) return true;
    set.add(id);
    if (set.size > 64) {
      const oldest = set.values().next().value;
      if (oldest !== undefined) set.delete(oldest);
    }
    return false;
  }, []);

  useEffect(() => {
    if (!isGenerating) return;
    const tick = () => {
      setElapsedSec(Math.max(0, (Date.now() - startedAtMsRef.current) / 1000));
    };
    tick();
    const id = window.setInterval(tick, 150);
    return () => window.clearInterval(id);
  }, [isGenerating]);

  const finishGeneratingState = useCallback((clearId?: string) => {
    streamActiveRef.current = false;
    pendingResumeIdRef.current = null;
    abortRef.current = null;
    setIsGenerating(false);
    setIsCancelling(false);
    setActiveRequestId(null);
    setActiveStage(null);
    setProgress(null);
    clearActiveGenerationSession(clearId);
  }, []);

  const runStreamLifecycle = useCallback(
    async (
      openStream: (
        callbacks: StreamCallbacks,
        signal: AbortSignal,
      ) => Promise<StreamOutcome>,
      opts: {
        initialRequestId?: string | null;
        initialRecipe?: string;
        initialStartedAtMs?: number;
        initialStage?: string;
        initialProgress?: GenerateProgressEvent | null;
        notifyResumed?: boolean;
      } = {},
    ) => {
      const controller = new AbortController();
      abortRef.current = controller;
      streamActiveRef.current = true;
      pendingResumeIdRef.current = null;

      let reqId: string | null = opts.initialRequestId ?? null;
      let focusedFirstBatch = false;
      let resumedToastShown = false;

      startedAtMsRef.current = opts.initialStartedAtMs ?? Date.now();
      setGenerationError(null);
      setIsGenerating(true);
      setIsCancelling(false);
      setActiveRequestId(reqId);
      setActiveStage(opts.initialStage ?? "accepted");
      setProgress(opts.initialProgress ?? null);

      try {
        const { result, cancelled, notFound } = await openStream(
          {
            onAccepted: (acceptedId, meta) => {
              reqId = acceptedId;
              setActiveRequestId(acceptedId);
              if (typeof meta?.started_at_ms === "number" && meta.started_at_ms > 0) {
                startedAtMsRef.current = meta.started_at_ms;
                setElapsedSec(Math.max(0, (Date.now() - meta.started_at_ms) / 1000));
              }
              if (meta?.first_batch_filename) {
                focusedFirstBatch = true;
              }
              if (!meta?.finished) {
                saveActiveGenerationSession({
                  requestId: acceptedId,
                  recipe: meta?.recipe ?? opts.initialRecipe ?? "",
                  startedAtMs: startedAtMsRef.current,
                  backendUrl,
                });
                if (opts.notifyResumed && meta?.attached && !resumedToastShown) {
                  resumedToastShown = true;
                  pushToast("info", messages.toasts.generationResumed);
                }
              }
            },
            onQueued: () => setActiveStage("queued"),
            onStarted: () => setActiveStage("started"),
            onProgress: (ev) => {
              setActiveStage(ev.stage);
              setProgress(ev);
            },
            onBatchCompleted: (ev) => {
              if (ev.batch_index === 0 && ev.first_filename) {
                focusedFirstBatch = true;
                onBatchCompletedRef.current?.(ev.first_filename);
              }
            },
            onCancelled: () => pushToast("info", messages.toasts.generationCancelled),
          },
          controller.signal,
        );

        if (notFound) {
          markRequestSettled(reqId);
          finishGeneratingState(reqId ?? undefined);
          await onGeneratedRef.current(undefined);
          return;
        }

        if (result && !cancelled) {
          const settledId = reqId ?? result.request_id ?? null;
          const alreadySettled = markRequestSettled(settledId);
          setLastTimings(result.timings);
          finishGeneratingState(settledId ?? undefined);
          await onGeneratedRef.current(focusedFirstBatch ? undefined : result.filename);
          if (!alreadySettled) {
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
          return;
        }

        markRequestSettled(reqId);
        finishGeneratingState(reqId ?? undefined);
      } catch (err) {
        // Keep generation session alive across transient WS disconnects so the
        // backend 30s watchdog + client auto-reconnect seamlessly resume it.
        if (err instanceof MditApiError && err.code === "WS_DISCONNECTED" && reqId) {
          streamActiveRef.current = false;
          abortRef.current = null;
          pendingResumeIdRef.current = reqId;
          setIsGenerating(true);
          setIsCancelling(false);
          setActiveStage("reconnecting");
          pushToast("info", messages.toasts.generationReconnecting);
          return;
        }

        // If another tab won a millisecond-level race to start generation, attach
        // smoothly to the winning job instead of showing a failure error banner.
        if (err instanceof MditApiError && err.code === "BUSY") {
          const body = err.body as { active_request_id?: string } | undefined;
          const winnerId =
            typeof body?.active_request_id === "string" ? body.active_request_id : null;
          if (winnerId) {
            streamActiveRef.current = false;
            abortRef.current = null;
            pendingResumeIdRef.current = winnerId;
            setIsGenerating(false);
            setIsCancelling(false);
            setActiveStage(null);
            setResumeNonce((n) => n + 1);
            return;
          }
        }

        markRequestSettled(reqId);
        finishGeneratingState(reqId ?? undefined);
        if (err instanceof DOMException && err.name === "AbortError") {
          pushToast("info", messages.toasts.generationAborted);
        } else {
          const msg =
            err instanceof Error ? err.message : messages.toasts.generationFailed;
          setGenerationError(msg);
          pushToast("error", msg);
        }
      }
    },
    [
      backendUrl,
      finishGeneratingState,
      fmt,
      markRequestSettled,
      messages.toasts.generationAborted,
      messages.toasts.generationCancelled,
      messages.toasts.generationDone,
      messages.toasts.generationDoneBatch,
      messages.toasts.generationFailed,
      messages.toasts.generationReconnecting,
      messages.toasts.generationResumed,
      pushToast,
    ],
  );

  // Auto-attach when online: resumes after WS drop, page refresh, or across sibling tabs.
  useEffect(() => {
    if (connectionState !== "online" || streamActiveRef.current) return;

    const settled = settledRequestIdsRef.current;
    const serverJob =
      activeServerJob && !settled.has(activeServerJob.request_id)
        ? activeServerJob
        : null;
    const rawPendingId = pendingResumeIdRef.current;
    const pendingId = rawPendingId && !settled.has(rawPendingId) ? rawPendingId : null;
    if (rawPendingId && !pendingId) {
      pendingResumeIdRef.current = null;
    }
    const rawSavedSession = loadActiveGenerationSession(backendUrl);
    const savedSession =
      rawSavedSession && !settled.has(rawSavedSession.requestId)
        ? rawSavedSession
        : null;
    if (rawSavedSession && !savedSession) {
      clearActiveGenerationSession(rawSavedSession.requestId);
    }

    const targetId = serverJob?.request_id ?? pendingId ?? savedSession?.requestId ?? null;
    if (!targetId) return;

    const notifyResumed = Boolean(pendingId || savedSession);
    void runStreamLifecycle(
      (callbacks, signal) => client.attachGenerateStream(targetId, callbacks, signal),
      {
        initialRequestId: targetId,
        initialRecipe: serverJob?.recipe ?? savedSession?.recipe ?? "",
        initialStartedAtMs: serverJob?.started_at_ms ?? savedSession?.startedAtMs,
        initialStage: serverJob?.stage ?? "accepted",
        initialProgress: serverJob?.progress ?? null,
        notifyResumed,
      },
    );
  }, [
    activeServerJob,
    backendUrl,
    client,
    connectionState,
    resumeNonce,
    runStreamLifecycle,
  ]);

  const interrupt = useCallback(async () => {
    if (!isGenerating && !pendingResumeIdRef.current) return;
    setIsCancelling(true);
    const reqId = activeRequestIdRef.current ?? pendingResumeIdRef.current;
    pendingResumeIdRef.current = null;
    clearActiveGenerationSession(reqId ?? undefined);
    try {
      if (reqId) await client.cancelRequest(reqId);
      else await client.cancelAll();
    } catch {
      // fallback to aborting stream
    }
    if (abortRef.current) {
      abortRef.current.abort();
    } else {
      finishGeneratingState(reqId ?? undefined);
    }
  }, [client, finishGeneratingState, isGenerating]);

  const cancel = async () => {
    if ((!isGenerating && !pendingResumeIdRef.current) || isCancelling) return;
    setIsCancelling(true);
    const reqId = activeRequestIdRef.current ?? pendingResumeIdRef.current;
    pendingResumeIdRef.current = null;
    clearActiveGenerationSession(reqId ?? undefined);
    try {
      if (reqId) await client.cancelRequest(reqId);
      else await client.cancelAll();
    } catch {
      if (abortRef.current) {
        abortRef.current.abort();
      } else {
        finishGeneratingState(reqId ?? undefined);
      }
    }
  };

  const generate = async () => {
    if (
      !selectedRecipe ||
      !isSelectedLoaded ||
      isGenerating ||
      streamActiveRef.current ||
      connectionState !== "online"
    ) {
      return;
    }

    const isVideoStoryboardRecipe = selectedRecipe.request_schema.some(
      (f) => f.widget === "storyboard",
    );
    const safeBatchCount = isVideoStoryboardRecipe
      ? 1
      : Math.max(1, Math.min(64, Math.round(batchCount || 1)));
    const safeBatchSize = isVideoStoryboardRecipe
      ? 1
      : Math.max(1, Math.min(16, Math.round(batchSize || 1)));

    await runStreamLifecycle(
      (callbacks, signal) =>
        client.generateStream(
          {
            recipe: selectedRecipe.id,
            params: currentParams,
            batch_count: safeBatchCount,
            batch_size: safeBatchSize,
          },
          callbacks,
          signal,
        ),
      {
        initialRecipe: selectedRecipe.id,
        initialStartedAtMs: Date.now(),
        initialStage: "accepted",
      },
    );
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
