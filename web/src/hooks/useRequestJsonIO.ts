import { useCallback, useState, type Dispatch, type SetStateAction } from "react";
import type {
  LoadRecipePayload,
  MditRequestDocument,
  RecipeEntry,
  ScannedModels,
  ServerInfo,
} from "../client";
import { useI18n } from "../i18n";
import { validateRequestJsonText } from "../requestValidation";
import type { PushToast } from "./useToasts";

export interface UseRequestJsonIOOptions {
  serverInfo: ServerInfo | null;
  scannedModels: ScannedModels | null;
  selectedRecipe: RecipeEntry | null;
  selectedRecipeId: string;
  currentLoadDraft: LoadRecipePayload | null;
  currentParams: Record<string, unknown>;
  isGenerating: boolean;
  interruptGeneration: () => Promise<void>;
  setSelectedRecipeId: Dispatch<SetStateAction<string>>;
  setParamsByRecipe: Dispatch<SetStateAction<Record<string, Record<string, unknown>>>>;
  setLoadDraftByRecipe: Dispatch<SetStateAction<Record<string, LoadRecipePayload>>>;
  openConfigModal: () => void;
  pushToast: PushToast;
}

export function useRequestJsonIO({
  serverInfo,
  scannedModels,
  selectedRecipe,
  selectedRecipeId,
  currentLoadDraft,
  currentParams,
  isGenerating,
  interruptGeneration,
  setSelectedRecipeId,
  setParamsByRecipe,
  setLoadDraftByRecipe,
  openConfigModal,
  pushToast,
}: UseRequestJsonIOOptions) {
  const { locale, messages, fmt, residencyLabel } = useI18n();
  const [importErrors, setImportErrors] = useState<string[]>([]);
  const [importSuccess, setImportSuccess] = useState<string | null>(null);

  const clearImportFeedback = useCallback(() => {
    setImportErrors([]);
    setImportSuccess(null);
  }, []);

  const importJsonFile = useCallback(
    async (file: File) => {
      setImportErrors([]);
      setImportSuccess(null);

      const fail = (msg: string) => {
        setImportErrors([msg]);
        openConfigModal();
        pushToast("error", msg);
      };

      const lowerName = file.name.toLowerCase();
      if (!lowerName.endsWith(".json") && file.type && !file.type.includes("json")) {
        fail(fmt(messages.toasts.unsupportedFile, { name: file.name }));
        return;
      }
      if (file.size > 4 * 1024 * 1024) {
        fail(fmt(messages.toasts.fileTooLarge, { name: file.name }));
        return;
      }

      let rawText: string;
      try {
        rawText = await file.text();
      } catch (err) {
        fail(
          fmt(messages.toasts.fileReadFailed, {
            error: err instanceof Error ? err.message : String(err),
          }),
        );
        return;
      }

      const recipes = serverInfo?.available_recipes ?? [];
      if (recipes.length === 0) {
        fail(messages.toasts.notConnected);
        return;
      }

      const outcome = validateRequestJsonText(rawText, recipes, scannedModels, locale);
      if (!outcome.ok || !outcome.recipe || !outcome.loadPayload || !outcome.params) {
        setImportErrors(outcome.errors);
        openConfigModal();
        pushToast(
          "error",
          fmt(messages.toasts.validationFailedCount, { count: outcome.errors.length }),
        );
        return;
      }

      const targetRecipe = outcome.recipe;
      if (isGenerating && targetRecipe.id !== selectedRecipeId) {
        await interruptGeneration();
      }
      setSelectedRecipeId(targetRecipe.id);
      setParamsByRecipe((prev) => ({ ...prev, [targetRecipe.id]: outcome.params! }));
      setLoadDraftByRecipe((prev) => ({ ...prev, [targetRecipe.id]: outcome.loadPayload! }));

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
      openConfigModal();
      pushToast("success", fmt(messages.toasts.importSuccessToast, { name: file.name }));
    },
    [
      fmt,
      interruptGeneration,
      isGenerating,
      locale,
      messages.toasts,
      openConfigModal,
      pushToast,
      residencyLabel,
      scannedModels,
      selectedRecipeId,
      serverInfo,
      setLoadDraftByRecipe,
      setParamsByRecipe,
      setSelectedRecipeId,
    ],
  );

  const exportJson = () => {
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

  return { importErrors, importSuccess, clearImportFeedback, importJsonFile, exportJson };
}
