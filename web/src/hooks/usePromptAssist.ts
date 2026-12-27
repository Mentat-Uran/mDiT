import { useCallback, useEffect, useRef, useState } from "react";
import type { ConnectionState, MditClient, RecipeEntry } from "../client";
import { useI18n } from "../i18n";
import type { PushToast } from "./useToasts";

export interface UsePromptAssistArgs {
  client: MditClient;
  connectionState: ConnectionState;
  selectedRecipe: RecipeEntry | null;
  onUpdateField: (recipeId: string, fieldKey: string, value: string) => void;
  pushToast: PushToast;
}

export function usePromptAssist({
  client,
  connectionState,
  selectedRecipe,
  onUpdateField,
  pushToast,
}: UsePromptAssistArgs) {
  const { messages, fmt } = useI18n();
  const [isPolishing, setIsPolishing] = useState(false);
  const [polishingField, setPolishingField] = useState<string | null>(null);
  const [undoMap, setUndoMap] = useState<Record<string, string>>({});

  const abortRef = useRef<AbortController | null>(null);
  const reqIdRef = useRef<string | null>(null);

  const cancel = useCallback(() => {
    const reqId = reqIdRef.current;
    if (reqId) {
      void client.cancelRequest(reqId).catch(() => {});
    }
    abortRef.current?.abort();
  }, [client]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const polish = useCallback(
    async (fieldKey: string, currentText: string) => {
      const recipeId = selectedRecipe?.id;
      if (!recipeId || connectionState !== "online" || isPolishing) return;
      const trimmed = currentText.trim();
      if (!trimmed) return;

      const undoKey = `${recipeId}:${fieldKey}`;
      setUndoMap((prev) => ({ ...prev, [undoKey]: currentText }));
      setIsPolishing(true);
      setPolishingField(fieldKey);

      const ctrl = new AbortController();
      abortRef.current = ctrl;
      reqIdRef.current = null;

      let streamed = "";
      let receivedDelta = false;

      try {
        const outcome = await client.promptAssistStream(
          { mode: "polish", prompt: trimmed },
          {
            onAccepted: (reqId) => {
              reqIdRef.current = reqId;
            },
            onDelta: (ev) => {
              receivedDelta = true;
              streamed += ev.delta;
              onUpdateField(recipeId, fieldKey, streamed);
            },
          },
          ctrl.signal,
        );

        if (outcome.cancelled) {
          if (!receivedDelta) {
            onUpdateField(recipeId, fieldKey, currentText);
          }
          return;
        }
        if (outcome.result) {
          onUpdateField(recipeId, fieldKey, outcome.result.text);
          if (outcome.result.tokens_per_sec > 0) {
            pushToast(
              "success",
              fmt(messages.composer.promptAssistDone, {
                tps: outcome.result.tokens_per_sec.toFixed(1),
              }),
            );
          }
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          if (!receivedDelta) {
            onUpdateField(recipeId, fieldKey, currentText);
          }
          return;
        }
        if (!receivedDelta) {
          onUpdateField(recipeId, fieldKey, currentText);
        }
        const msg =
          err instanceof Error ? err.message : messages.composer.promptAssistFailed;
        pushToast("error", msg);
      } finally {
        abortRef.current = null;
        reqIdRef.current = null;
        setIsPolishing(false);
        setPolishingField(null);
      }
    },
    [
      client,
      connectionState,
      fmt,
      isPolishing,
      messages.composer.promptAssistDone,
      messages.composer.promptAssistFailed,
      onUpdateField,
      pushToast,
      selectedRecipe,
    ],
  );

  const canUndo = useCallback(
    (fieldKey: string) => {
      const recipeId = selectedRecipe?.id;
      if (!recipeId) return false;
      return Object.prototype.hasOwnProperty.call(undoMap, `${recipeId}:${fieldKey}`);
    },
    [selectedRecipe, undoMap],
  );

  const undo = useCallback(
    (fieldKey: string) => {
      const recipeId = selectedRecipe?.id;
      if (!recipeId) return;
      const undoKey = `${recipeId}:${fieldKey}`;
      const prevText = undoMap[undoKey];
      if (prevText === undefined) return;
      onUpdateField(recipeId, fieldKey, prevText);
      setUndoMap((prev) => {
        const next = { ...prev };
        delete next[undoKey];
        return next;
      });
    },
    [onUpdateField, selectedRecipe, undoMap],
  );

  return {
    isPolishing,
    polishingField,
    polish,
    cancel,
    canUndo,
    undo,
  };
}
