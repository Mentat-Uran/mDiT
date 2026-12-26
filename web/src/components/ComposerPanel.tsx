import { useEffect, useState } from "react";
import type { FieldSpec, OutputItem, RecipeEntry, SseProgressEvent } from "../api";
import { useI18n } from "../i18n";
import {
  Button,
  Collapsible,
  DockPanel,
  HelpTip,
  IconClose,
  IconDice,
  IconPlus,
  IconSliders,
  IconSpark,
  IconStop,
  Input,
  NumberField,
  ScrollArea,
  Select,
  Switch,
  Textarea,
} from "../ui";
import { ImageInputField } from "./ImageInputField";
import { ResolutionField } from "./ResolutionField";
import styles from "./ComposerPanel.module.scss";

export interface ComposerPanelProps {
  open?: boolean;
  recipe: RecipeEntry | null;
  params: Record<string, unknown>;
  onChangeParams: (next: Record<string, unknown>) => void;
  baseUrl?: string;
  outputs?: OutputItem[];
  isLoaded: boolean;
  isLoadingRecipe: boolean;
  isGenerating: boolean;
  isCancelling: boolean;
  canGenerate: boolean;
  progress: SseProgressEvent | null;
  activeStage: string | null;
  elapsedSec: number;
  onGenerate: () => void;
  onCancel: () => void;
  onOpenRecipeConfig: () => void;
  width?: number;
  minWidth?: number;
  maxWidth?: number;
  onResizeWidth?: (nextWidth: number) => void;
  onResetWidth?: () => void;
}

export function ComposerPanel({
  open = true,
  recipe,
  params,
  onChangeParams,
  baseUrl = "",
  outputs = [],
  isLoaded,
  isLoadingRecipe,
  isGenerating,
  isCancelling,
  canGenerate,
  progress,
  activeStage,
  elapsedSec,
  onGenerate,
  onCancel,
  onOpenRecipeConfig,
  width,
  minWidth = 268,
  maxWidth = 560,
  onResizeWidth,
  onResetWidth,
}: ComposerPanelProps) {
  const {
    messages,
    fmt,
    fieldLabel,
    fieldPlaceholder,
    fieldDescription,
    optionLabel,
    stageLabel,
  } = useI18n();

  const [negOpen, setNegOpen] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [isResizing, setIsResizing] = useState(false);

  useEffect(() => {
    if (!isResizing || !onResizeWidth) return;
    const prevCursor = document.body.style.cursor;
    const prevSelect = document.body.style.userSelect;
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";

    const onMove = (e: MouseEvent) => {
      const clamped = Math.max(
        minWidth,
        Math.min(maxWidth, Math.round(e.clientX)),
      );
      onResizeWidth(clamped);
    };
    const onUp = () => setIsResizing(false);

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      document.body.style.cursor = prevCursor;
      document.body.style.userSelect = prevSelect;
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [isResizing, maxWidth, minWidth, onResizeWidth]);

  const recipeId = recipe?.id ?? "";
  const schema = recipe?.request_schema ?? [];
  const primaryFields = schema.filter((f) => f.group === "primary");
  const samplingFields = schema.filter((f) => f.group === "sampling");
  const advancedFields = schema.filter((f) => f.group === "advanced");

  const setField = (key: string, value: unknown) => {
    onChangeParams({ ...params, [key]: value });
  };

  const patchParams = (patch: Record<string, unknown>) => {
    onChangeParams({ ...params, ...patch });
  };

  const hasRequiredFilled = schema.every((f) => {
    if (!f.required) return true;
    if (f.widget === "resolution") {
      const wk = f.width_key || "width";
      const hk = f.height_key || "height";
      return Number(params[wk]) > 0 && Number(params[hk]) > 0;
    }
    const v = params[f.key];
    if (f.widget === "image_list") {
      const list = Array.isArray(v)
        ? v.filter((x) => typeof x === "string" && x.trim().length > 0)
        : [];
      return list.length >= (f.min ?? 1);
    }
    if (typeof v === "string") return v.trim().length > 0;
    return v !== undefined && v !== null;
  });

  const renderFieldLabel = (field: FieldSpec, right?: React.ReactNode) => {
    const label = fieldLabel(recipeId, field);
    const desc = fieldDescription(recipeId, field);
    return (
      <div className={styles.fieldHead}>
        <div className={styles.labelGroup}>
          <label className={styles.label} htmlFor={`f-${field.key}`}>
            {label}
          </label>
          {desc && <HelpTip text={desc} />}
        </div>
        {right}
      </div>
    );
  };

  const renderField = (field: FieldSpec) => {
    const val = params[field.key] ?? field.default;

    if (field.widget === "image" || field.widget === "image_list") {
      return (
        <div key={field.key} className={styles.fieldBlock}>
          {renderFieldLabel(field)}
          <ImageInputField
            field={field}
            recipeId={recipeId}
            value={val}
            baseUrl={baseUrl}
            outputs={outputs}
            onChange={(next) => setField(field.key, next)}
            onMatchDimensions={(wk, hk, w, h) => patchParams({ [wk]: w, [hk]: h })}
          />
        </div>
      );
    }

    if (field.widget === "textarea") {
      const isNegative = field.key === "negative_prompt";
      if (isNegative && !negOpen) {
        const hasNegText = typeof val === "string" && val.trim().length > 0;
        return (
          <button
            key={field.key}
            type="button"
            className={`${styles.negToggle} ${hasNegText ? styles.negToggleActive : ""}`}
            onClick={() => setNegOpen(true)}
          >
            <IconPlus size={12} />
            <span>{messages.composer.addNegativePrompt}</span>
            {hasNegText && <span className={styles.negDot} aria-hidden="true" />}
          </button>
        );
      }

      const isPrompt = field.key === "prompt" || field.required;
      return (
        <div key={field.key} className={styles.fieldBlock}>
          {renderFieldLabel(
            field,
            isNegative ? (
              <button
                type="button"
                className={styles.negHideBtn}
                onClick={() => setNegOpen(false)}
              >
                {messages.composer.hideNegativePrompt}
              </button>
            ) : undefined,
          )}
          <Textarea
            id={`f-${field.key}`}
            rows={field.rows ?? (isPrompt ? 4 : 2)}
            className={isPrompt ? styles.promptTextarea : ""}
            placeholder={fieldPlaceholder(recipeId, field)}
            value={typeof val === "string" ? val : ""}
            onChange={(e) => setField(field.key, e.target.value)}
            onKeyDown={(e) => {
              if (
                (e.ctrlKey || e.metaKey) &&
                e.key === "Enter" &&
                canGenerate &&
                isLoaded &&
                !isGenerating &&
                hasRequiredFilled
              ) {
                e.preventDefault();
                onGenerate();
              }
            }}
          />
        </div>
      );
    }

    if (field.widget === "text") {
      return (
        <div key={field.key} className={styles.fieldBlock}>
          {renderFieldLabel(field)}
          <Input
            id={`f-${field.key}`}
            placeholder={fieldPlaceholder(recipeId, field)}
            value={typeof val === "string" ? val : ""}
            onChange={(e) => setField(field.key, e.target.value)}
          />
        </div>
      );
    }

    if (field.widget === "resolution") {
      const wk = field.width_key || "width";
      const hk = field.height_key || "height";
      const w = Number(params[wk] ?? 1024);
      const h = Number(params[hk] ?? 1024);
      const mpLabel =
        w > 0 && h > 0
          ? `${((w * h) / 1_000_000).toFixed(2)} MP`
          : messages.composer.resolutionAutoNote;

      return (
        <div key={field.key} className={styles.fieldBlock}>
          {renderFieldLabel(field, <span className={styles.metaRight}>{mpLabel}</span>)}
          <ResolutionField field={field} params={params} onChange={patchParams} />
        </div>
      );
    }

    if (field.widget === "seed") {
      const strVal = val === null || val === undefined ? "" : String(val);
      return (
        <div key={field.key} className={`${styles.fieldBlock} ${styles.fullSpan}`}>
          {renderFieldLabel(field)}
          <div className={styles.seedRow}>
            <Input
              id={`f-${field.key}`}
              mono
              inputMode="numeric"
              className={styles.seedInput}
              placeholder={fieldPlaceholder(recipeId, field) || messages.common.random}
              value={strVal}
              onChange={(e) => {
                const cleaned = e.target.value.replace(/[^\d]/g, "");
                setField(field.key, cleaned === "" ? null : Number(cleaned));
              }}
            />
            <Button
              variant="secondary"
              size="sm"
              iconOnly
              onClick={() =>
                setField(field.key, Math.floor(Math.random() * 2_000_000_000))
              }
              title={messages.common.randomizeSeed}
              aria-label={messages.common.randomizeSeed}
            >
              <IconDice size={14} />
            </Button>
            {strVal !== "" && (
              <Button
                variant="ghost"
                size="sm"
                iconOnly
                onClick={() => setField(field.key, null)}
                title={messages.common.clearSeed}
                aria-label={messages.common.clearSeed}
              >
                <IconClose size={14} />
              </Button>
            )}
          </div>
        </div>
      );
    }

    if (field.widget === "boolean") {
      const desc = fieldDescription(recipeId, field);
      return (
        <div key={field.key} className={`${styles.switchCard} ${styles.fullSpan}`}>
          <div className={styles.fieldHead}>
            <div className={styles.labelGroup}>
              <span className={styles.label}>{fieldLabel(recipeId, field)}</span>
              {desc && <HelpTip text={desc} />}
            </div>
            <Switch
              id={`f-${field.key}`}
              checked={Boolean(val)}
              onChange={(checked) => setField(field.key, checked)}
            />
          </div>
        </div>
      );
    }

    if (field.widget === "select") {
      const opts = (field.options ?? []).map((o) => ({
        value: o.value,
        label: optionLabel(field.key, o),
      }));
      const wide = field.group === "primary";
      return (
        <div
          key={field.key}
          className={`${styles.fieldBlock} ${wide ? styles.fullSpan : ""}`}
        >
          {renderFieldLabel(field)}
          <Select
            id={`f-${field.key}`}
            ariaLabel={fieldLabel(recipeId, field)}
            value={String(val ?? "")}
            options={opts}
            onChange={(next) => setField(field.key, next)}
          />
        </div>
      );
    }

    const isInt = field.widget === "integer";
    const numVal = Number(val ?? field.default ?? 0);
    const defaultNum = Number(field.default ?? 0);
    const showSlider =
      field.group === "sampling" &&
      field.min !== undefined &&
      field.max !== undefined;

    return (
      <div key={field.key} className={styles.fieldBlock}>
        {renderFieldLabel(field)}
        <NumberField
          id={`f-${field.key}`}
          value={numVal}
          defaultValue={defaultNum}
          min={field.min}
          max={field.max}
          step={field.step ?? (isInt ? 1 : 0.05)}
          integer={isInt}
          showSlider={showSlider}
          onChange={(next) => setField(field.key, next)}
        />
      </div>
    );
  };

  const pct = Math.max(
    0,
    Math.min(100, Math.round((progress?.progress ?? (isGenerating ? 0.05 : 0)) * 100)),
  );
  const currentStageText = isCancelling
    ? messages.composer.interrupting
    : activeStage
      ? stageLabel(activeStage)
      : messages.common.loading;

  const panelWidth = width ?? 344;

  return (
    <DockPanel
      side="left"
      open={open}
      width={panelWidth}
      disableTransition={isResizing}
      ariaLabel={recipe ? recipe.id : "Composer"}
      className={isResizing ? styles.resizing : ""}
      innerClassName={styles.panel}
    >
      <ScrollArea className={styles.scroll} contentClassName={styles.scrollContent}>
        {!recipe ? (
          <div className={styles.empty}>{messages.composer.connectPrompt}</div>
        ) : (
          <>
            {!isLoaded && (
              <div className={styles.unloadedCard}>
                <div className={styles.unloadedText}>
                  <strong>
                    {fmt(messages.composer.notLoadedTitle, { recipe: recipe.id })}
                  </strong>
                  <span>{messages.composer.notLoadedDesc}</span>
                </div>
                <Button
                  variant="primary"
                  size="sm"
                  fullWidth
                  disabled={isLoadingRecipe}
                  onClick={onOpenRecipeConfig}
                >
                  {isLoadingRecipe
                    ? messages.header.loadingRecipe
                    : messages.composer.configureAndLoad}
                </Button>
              </div>
            )}

            {primaryFields.map(renderField)}

            {samplingFields.length > 0 && (
              <div className={styles.grid2}>{samplingFields.map(renderField)}</div>
            )}

            {advancedFields.length > 0 && (
              <Collapsible
                open={advancedOpen}
                onToggle={() => setAdvancedOpen((v) => !v)}
                title={messages.composer.advancedSection}
                icon={<IconSliders size={13} />}
                badge={advancedFields.length}
              >
                <div className={styles.grid2}>{advancedFields.map(renderField)}</div>
              </Collapsible>
            )}
          </>
        )}
      </ScrollArea>

      <div className={styles.footer}>
        {isGenerating && (
          <div className={styles.progressBox}>
            <div className={styles.progressTop}>
              <span className={styles.progressStage}>{currentStageText}</span>
              <span className={styles.progressStat}>
                {progress?.stage === "denoise" && progress.total_steps > 0
                  ? `${progress.step}/${progress.total_steps} · ${(progress.step_ms / 1000).toFixed(2)}s`
                  : `${pct}% · ${fmt(messages.composer.elapsed, { sec: elapsedSec.toFixed(1) })}`}
              </span>
            </div>
            <div className={styles.progressTrack}>
              <div className={styles.progressFill} style={{ width: `${pct}%` }} />
            </div>
          </div>
        )}

        {isGenerating ? (
          <Button
            variant="danger"
            size="lg"
            fullWidth
            disabled={isCancelling}
            onClick={onCancel}
          >
            <IconStop size={14} />
            <span>
              {isCancelling
                ? messages.composer.cancelling
                : messages.composer.cancelGeneration}
            </span>
          </Button>
        ) : (
          <Button
            variant="primary"
            size="lg"
            fullWidth
            disabled={!canGenerate || !isLoaded || isLoadingRecipe || !hasRequiredFilled}
            onClick={onGenerate}
          >
            <IconSpark size={15} />
            <span>
              {!isLoaded ? messages.composer.loadFirst : messages.composer.generate}
            </span>
            {isLoaded && <kbd className={styles.kbd}>Ctrl↵</kbd>}
          </Button>
        )}
      </div>

      {onResizeWidth && (
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label={messages.composer.resizeHandle}
          aria-valuemin={minWidth}
          aria-valuemax={maxWidth}
          aria-valuenow={width}
          tabIndex={0}
          title={messages.composer.resizeHandle}
          className={`${styles.resizeHandle} ${isResizing ? styles.resizeHandleActive : ""}`}
          onMouseDown={(e) => {
            if (e.button !== 0) return;
            e.preventDefault();
            setIsResizing(true);
          }}
          onDoubleClick={() => onResetWidth?.()}
          onKeyDown={(e) => {
            const cur = width ?? 344;
            if (e.key === "ArrowLeft") {
              e.preventDefault();
              onResizeWidth(Math.max(minWidth, cur - 16));
            } else if (e.key === "ArrowRight") {
              e.preventDefault();
              onResizeWidth(Math.min(maxWidth, cur + 16));
            } else if (e.key === "Home") {
              e.preventDefault();
              onResetWidth?.();
            }
          }}
        />
      )}
    </DockPanel>
  );
}
