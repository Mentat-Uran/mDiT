import { useEffect, useMemo, useRef, useState } from "react";
import type {
  LoadRecipePayload,
  LoraEntry,
  ModelFieldSpec,
  RecipeEntry,
  ScannedModels,
} from "../api";
import { useI18n } from "../i18n";
import {
  Badge,
  Button,
  Dialog,
  IconPlus,
  IconRefresh,
  IconTrash,
  IconUpload,
  Input,
  NumberField,
  ScrollArea,
  SegmentedControl,
  Select,
} from "../ui";
import styles from "./RecipeConfigModal.module.scss";

export interface RecipeConfigModalProps {
  open?: boolean;
  recipes: RecipeEntry[];
  activeRecipeId: string;
  loadedRecipeId: string | null;
  scanned: ScannedModels | null;
  draftsByRecipe: Record<string, LoadRecipePayload>;
  isLoading: boolean;
  isGenerating: boolean;
  importErrors: string[];
  importSuccess: string | null;
  onUpdateDraft: (recipeId: string, draft: LoadRecipePayload) => void;
  onClearImportFeedback: () => void;
  onRefreshScan: () => void;
  onLoad: (payload: LoadRecipePayload) => Promise<void>;
  onUnload: () => Promise<void>;
  onImportRequestJson: () => void;
  onDropJsonFile: (file: File) => Promise<void>;
  onClose: () => void;
}

export function RecipeConfigModal({
  open = true,
  recipes,
  activeRecipeId,
  loadedRecipeId,
  scanned,
  draftsByRecipe,
  isLoading,
  isGenerating,
  importErrors,
  importSuccess,
  onUpdateDraft,
  onClearImportFeedback,
  onRefreshScan,
  onLoad,
  onUnload,
  onImportRequestJson,
  onDropJsonFile,
  onClose,
}: RecipeConfigModalProps) {
  const {
    messages,
    fmt,
    recipeLabel,
    recipeDescription,
    modelSlotLabel,
    residencyLabel,
    residencyHint,
  } = useI18n();

  const [browsingId, setBrowsingId] = useState<string>(
    () => activeRecipeId || recipes[0]?.id || "",
  );
  const [search, setSearch] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const detailViewportRef = useRef<HTMLDivElement | null>(null);

  // Sync browsing target when activeRecipeId changes (e.g. after JSON import)
  useEffect(() => {
    if (activeRecipeId && recipes.some((r) => r.id === activeRecipeId)) {
      setBrowsingId(activeRecipeId);
    }
  }, [activeRecipeId, recipes]);

  useEffect(() => {
    if (detailViewportRef.current) {
      detailViewportRef.current.scrollTop = 0;
    }
  }, [browsingId]);

  const selectedRecipe =
    recipes.find((r) => r.id === browsingId) ?? recipes[0] ?? null;

  const groupedRecipes = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = q
      ? recipes.filter((r) => {
          const hay = `${r.id} ${r.family} ${r.label} ${recipeLabel(r)}`.toLowerCase();
          return hay.includes(q);
        })
      : recipes;

    const groups = new Map<string, RecipeEntry[]>();
    for (const r of filtered) {
      const fam = r.family || "other";
      const list = groups.get(fam) ?? [];
      list.push(r);
      groups.set(fam, list);
    }
    return Array.from(groups.entries());
  }, [recipes, search, recipeLabel]);

  if (!selectedRecipe) return null;

  const currentDraft: LoadRecipePayload =
    draftsByRecipe[selectedRecipe.id] ?? selectedRecipe.default_load;
  const residency = currentDraft.residency;
  const models = currentDraft.models || {};

  const updateDraft = (patch: Partial<LoadRecipePayload>) => {
    onUpdateDraft(selectedRecipe.id, {
      ...currentDraft,
      recipe: selectedRecipe.id,
      ...patch,
    });
  };

  const setModelField = (key: string, value: unknown) => {
    updateDraft({ models: { ...models, [key]: value } });
  };

  const isSelectedLoaded = loadedRecipeId === selectedRecipe.id;
  const hasAnyLoaded = Boolean(loadedRecipeId);

  const renderSlot = (slot: ModelFieldSpec) => {
    const candidates = scanned?.categories?.[slot.category] ?? [];
    const slotTitle = modelSlotLabel(selectedRecipe.id, slot);

    if (slot.kind === "lora_list") {
      const list = Array.isArray(models[slot.key])
        ? (models[slot.key] as LoraEntry[])
        : [];
      const addLora = () => {
        setModelField(slot.key, [...list, { path: candidates[0] || "", strength: 0.5 }]);
      };
      const updateItem = (idx: number, patch: Partial<LoraEntry>) => {
        setModelField(
          slot.key,
          list.map((it, i) => (i === idx ? { ...it, ...patch } : it)),
        );
      };
      const removeItem = (idx: number) => {
        setModelField(
          slot.key,
          list.filter((_, i) => i !== idx),
        );
      };

      return (
        <div key={slot.key} className={styles.field}>
          <div className={styles.fieldHead}>
            <span className={styles.label}>
              {slotTitle} ({list.length})
            </span>
            <Button variant="secondary" size="xs" onClick={addLora}>
              <IconPlus size={12} />
              <span>{messages.configModal.addLora}</span>
            </Button>
          </div>
          {list.length === 0 ? (
            <div className={styles.emptyLora}>{messages.configModal.noLoras}</div>
          ) : (
            <div className={styles.loraList}>
              {list.map((item, idx) => {
                const pathOpts = [
                  ...(item.path && !candidates.includes(item.path)
                    ? [{ value: item.path, label: item.path }]
                    : []),
                  ...candidates.map((c) => ({ value: c, label: c })),
                ];
                return (
                  <div key={idx} className={styles.loraRow}>
                    <Select
                      mono
                      value={item.path || ""}
                      options={pathOpts}
                      placeholder={messages.configModal.selectLora}
                      onChange={(nextPath) => updateItem(idx, { path: nextPath })}
                    />
                    <NumberField
                      value={item.strength}
                      defaultValue={0.5}
                      min={-2}
                      max={2}
                      step={0.05}
                      ariaLabel={messages.configModal.loraStrength}
                      onChange={(strength) => updateItem(idx, { strength })}
                    />
                    <Button
                      variant="ghostDanger"
                      size="xs"
                      iconOnly
                      onClick={() => removeItem(idx)}
                      title={messages.common.remove}
                      aria-label={messages.common.remove}
                    >
                      <IconTrash size={14} />
                    </Button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      );
    }

    const currentVal =
      typeof models[slot.key] === "string" ? (models[slot.key] as string) : "";
    const options = [
      ...(currentVal && !candidates.includes(currentVal)
        ? [{ value: currentVal, label: currentVal }]
        : []),
      ...candidates.map((c) => ({ value: c, label: c })),
    ];

    return (
      <div key={slot.key} className={styles.field}>
        <label className={styles.label} htmlFor={`model-slot-${slot.key}`}>
          {slotTitle}
          {slot.required && <span className={styles.req}>*</span>}
        </label>
        <Select
          id={`model-slot-${slot.key}`}
          mono
          value={currentVal}
          options={options}
          placeholder={messages.configModal.selectWeight}
          onChange={(next) => setModelField(slot.key, next)}
        />
      </div>
    );
  };

  const residencyOptions = selectedRecipe.residency_options.map((opt) => ({
    value: opt,
    label: residencyLabel(opt),
    title: residencyHint(opt),
  }));

  const primaryActionText = isLoading
    ? messages.configModal.loadingWeights
    : isSelectedLoaded
      ? messages.configModal.reloadAndApply
      : hasAnyLoaded
        ? messages.configModal.switchAndLoad
        : messages.configModal.loadNow;

  return (
    <Dialog
      open={open}
      size="lg"
      flushBody
      title={messages.configModal.modalTitle}
      subtitle={messages.configModal.modalSubtitle}
      closeLabel={messages.common.close}
      onClose={onClose}
      onDragOver={(e) => {
        e.preventDefault();
        e.stopPropagation();
        if (!dragOver) setDragOver(true);
      }}
      onDragLeave={(e) => {
        e.preventDefault();
        e.stopPropagation();
        const related = e.relatedTarget as Node | null;
        if (!related || !e.currentTarget.contains(related)) setDragOver(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        e.stopPropagation();
        setDragOver(false);
        const file = e.dataTransfer.files?.[0];
        if (file) void onDropJsonFile(file);
      }}
      footer={
        <>
          <div>
            {hasAnyLoaded && (
              <Button
                variant="ghostDanger"
                size="sm"
                disabled={isLoading}
                onClick={() => void onUnload()}
              >
                {messages.configModal.unload}
              </Button>
            )}
          </div>
          <div className={styles.footActions}>
            <Button variant="ghost" size="sm" onClick={onClose} disabled={isLoading}>
              {messages.common.cancel}
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={isLoading}
              onClick={() =>
                void onLoad({
                  recipe: selectedRecipe.id,
                  residency,
                  models,
                })
              }
            >
              {primaryActionText}
            </Button>
          </div>
        </>
      }
    >
      <div className={styles.split}>
        <nav className={styles.sidebar} aria-label={messages.header.selectRecipe}>
          <div className={styles.searchWrap}>
            <Input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder={messages.configModal.searchPlaceholder}
              aria-label={messages.configModal.searchPlaceholder}
            />
          </div>

          <ScrollArea
            className={styles.recipeList}
            contentClassName={styles.recipeListContent}
          >
            {groupedRecipes.length === 0 ? (
              <div className={styles.noMatches}>{messages.configModal.noMatches}</div>
            ) : (
              groupedRecipes.map(([family, items]) => (
                <div key={family} className={styles.familyGroup}>
                  <span className={styles.familyLabel}>
                    {family.replace(/_/g, " ")}
                  </span>
                  {items.map((r) => {
                    const isActive = r.id === selectedRecipe.id;
                    const isLoaded = r.id === loadedRecipeId;
                    return (
                      <button
                        key={r.id}
                        type="button"
                        className={`${styles.recipeItem} ${isActive ? styles.active : ""}`}
                        onClick={() => setBrowsingId(r.id)}
                      >
                        <div className={styles.recipeItemTop}>
                          <span className={styles.recipeItemTitle}>{recipeLabel(r)}</span>
                          {isLoaded && (
                            <span
                              className={styles.loadedDot}
                              title={messages.configModal.currentlyLoaded}
                            />
                          )}
                        </div>
                        <span className={styles.recipeItemId}>{r.id}</span>
                      </button>
                    );
                  })}
                </div>
              ))
            )}
          </ScrollArea>
        </nav>

        <ScrollArea
          viewportRef={detailViewportRef}
          className={styles.detail}
          contentClassName={styles.detailContent}
        >
          <div key={selectedRecipe.id} className={styles.detailAnim}>
            <div className={styles.detailHead}>
            <div className={styles.detailTitleRow}>
              <h3 className={styles.detailTitle}>{recipeLabel(selectedRecipe)}</h3>
              {isSelectedLoaded ? (
                <Badge tone="ok">{messages.configModal.currentlyLoaded}</Badge>
              ) : (
                <Badge tone="neutral" mono>
                  {selectedRecipe.id}
                </Badge>
              )}
            </div>
            <p className={styles.detailDesc}>{recipeDescription(selectedRecipe)}</p>
          </div>

          <div
            className={`${styles.dropzone} ${dragOver ? styles.dragOver : ""}`}
            onClick={onImportRequestJson}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                onImportRequestJson();
              }
            }}
          >
            <div className={styles.dropIcon}>
              <IconUpload size={14} />
            </div>
            <div className={styles.dropText}>
              <strong>
                {dragOver ? messages.configModal.dropActive : messages.configModal.dropTitle}
              </strong>
              <span>{messages.configModal.dropHint}</span>
            </div>
          </div>

          {importErrors.length > 0 && (
            <div className={`${styles.alert} ${styles.alertError}`} role="alert">
              <div className={styles.alertHead}>
                <strong>
                  {fmt(messages.configModal.validationFailed, {
                    count: importErrors.length,
                  })}
                </strong>
                <Button variant="ghostDanger" size="xs" onClick={onClearImportFeedback}>
                  {messages.common.clear}
                </Button>
              </div>
              <ul>
                {importErrors.map((err, i) => (
                  <li key={i}>{err}</li>
                ))}
              </ul>
            </div>
          )}

          {importSuccess && importErrors.length === 0 && (
            <div className={`${styles.alert} ${styles.alertSuccess}`}>
              <span>{importSuccess}</span>
              <Button variant="ghost" size="xs" onClick={onClearImportFeedback}>
                {messages.common.close}
              </Button>
            </div>
          )}

          {isGenerating && (
            <div className={`${styles.alert} ${styles.alertWarn}`}>
              {messages.configModal.generatingWarning}
            </div>
          )}

          <div className={styles.field}>
            <div className={styles.fieldHead}>
              <span className={styles.label}>{messages.configModal.residencyLabel}</span>
              <Button
                variant="ghost"
                size="xs"
                iconOnly
                onClick={onRefreshScan}
                title={`${messages.configModal.rescanModels}${
                  scanned?.models_dir ? ` (${scanned.models_dir})` : ""
                }`}
                aria-label={messages.configModal.rescanModels}
              >
                <IconRefresh size={13} />
              </Button>
            </div>
            <SegmentedControl
              fullWidth
              value={residency}
              options={residencyOptions}
              ariaLabel={messages.configModal.residencyLabel}
              onChange={(nextResidency) => updateDraft({ residency: nextResidency })}
            />
            {residencyHint(residency) && (
              <span className={styles.residencyHint}>{residencyHint(residency)}</span>
            )}
          </div>

            {selectedRecipe.model_schema.map(renderSlot)}
          </div>
        </ScrollArea>
      </div>
    </Dialog>
  );
}
