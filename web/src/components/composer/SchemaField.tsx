import type { ReactNode } from "react";
import type { FieldSpec, OutputItem } from "../../client";
import { useI18n } from "../../i18n";
import {
  Button,
  HelpTip,
  IconClose,
  IconDice,
  IconPlus,
  IconSpark,
  Input,
  NumberField,
  Select,
  Switch,
  Textarea,
} from "../../ui";
import { ImageInputField } from "../ImageInputField";
import { ResolutionField } from "../ResolutionField";
import { StoryboardField } from "../StoryboardField";
import styles from "../ComposerPanel.module.scss";

export interface SchemaFieldProps {
  field: FieldSpec;
  recipeId: string;
  params: Record<string, unknown>;
  baseUrl: string;
  outputs: OutputItem[];
  negOpen: boolean;
  onSetNegOpen: (open: boolean) => void;
  canQuickGenerate: boolean;
  onGenerate: () => void;
  canPolishPrompt?: boolean;
  isPolishingPrompt?: boolean;
  polishingField?: string | null;
  onPolishPrompt?: (fieldKey: string, currentText: string) => void;
  onCancelPolishPrompt?: () => void;
  canUndoPolishPrompt?: (fieldKey: string) => boolean;
  onUndoPolishPrompt?: (fieldKey: string) => void;
  onChangeField: (key: string, value: unknown) => void;
  onPatchParams: (patch: Record<string, unknown>) => void;
}

export function SchemaField({
  field,
  recipeId,
  params,
  baseUrl,
  outputs,
  negOpen,
  onSetNegOpen,
  canQuickGenerate,
  onGenerate,
  canPolishPrompt = false,
  isPolishingPrompt = false,
  polishingField = null,
  onPolishPrompt,
  onCancelPolishPrompt,
  canUndoPolishPrompt,
  onUndoPolishPrompt,
  onChangeField,
  onPatchParams,
}: SchemaFieldProps) {
  const { messages, fieldLabel, fieldPlaceholder, fieldDescription, optionLabel } = useI18n();
  const val = params[field.key] ?? field.default;

  const renderLabel = (right?: ReactNode) => {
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

  if (field.widget === "storyboard") {
    return (
      <div className={styles.fieldBlock}>
        <StoryboardField
          field={field}
          params={params}
          value={val}
          canQuickGenerate={canQuickGenerate}
          onGenerate={onGenerate}
          onChange={(next) => onChangeField(field.key, next)}
          onPatchParams={onPatchParams}
        />
      </div>
    );
  }

  if (
    field.widget === "image" ||
    field.widget === "image_list" ||
    field.widget === "video_list" ||
    field.widget === "audio_list"
  ) {
    return (
      <div className={styles.fieldBlock}>
        {renderLabel()}
        <ImageInputField
          field={field}
          recipeId={recipeId}
          value={val}
          baseUrl={baseUrl}
          outputs={outputs}
          onChange={(next) => onChangeField(field.key, next)}
          onMatchDimensions={(wk, hk, w, h) => onPatchParams({ [wk]: w, [hk]: h })}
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
          type="button"
          className={`${styles.negToggle} ${hasNegText ? styles.negToggleActive : ""}`}
          onClick={() => onSetNegOpen(true)}
        >
          <IconPlus size={12} />
          <span>{messages.composer.addNegativePrompt}</span>
          {hasNegText && <span className={styles.negDot} aria-hidden="true" />}
        </button>
      );
    }

    const isPrompt = field.key === "prompt" || field.required;
    const textVal = typeof val === "string" ? val : "";
    const hasText = textVal.trim().length > 0;
    const isThisFieldPolishing = isPolishingPrompt && polishingField === field.key;
    const showPolishBar = isPrompt && !isNegative && Boolean(onPolishPrompt);
    const hasUndo = Boolean(canUndoPolishPrompt?.(field.key));

    return (
      <div className={styles.fieldBlock}>
        {renderLabel(
          isNegative ? (
            <button
              type="button"
              className={styles.negHideBtn}
              onClick={() => onSetNegOpen(false)}
            >
              {messages.composer.hideNegativePrompt}
            </button>
          ) : undefined,
        )}
        <Textarea
          id={`f-${field.key}`}
          rows={field.rows ?? (isPrompt ? 4 : 2)}
          className={`${isPrompt ? styles.promptTextarea : ""} ${
            isThisFieldPolishing ? styles.promptAssisting : ""
          }`}
          placeholder={fieldPlaceholder(recipeId, field)}
          value={textVal}
          readOnly={isThisFieldPolishing}
          onChange={(e) => onChangeField(field.key, e.target.value)}
          onKeyDown={(e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && canQuickGenerate) {
              e.preventDefault();
              onGenerate();
            }
          }}
        />
        {showPolishBar && (
          <div className={styles.promptFooter}>
            {isThisFieldPolishing ? (
              <button
                type="button"
                className={`${styles.promptActionBtn} ${styles.promptActionStop}`}
                onClick={() => onCancelPolishPrompt?.()}
              >
                {messages.composer.stopPromptAssist}
              </button>
            ) : (
              <>
                <button
                  type="button"
                  className={styles.promptActionBtn}
                  disabled={!canPolishPrompt || !hasText || isPolishingPrompt}
                  onClick={() => onPolishPrompt?.(field.key, textVal)}
                >
                  <IconSpark size={12} />
                  <span>{messages.composer.polishPrompt}</span>
                </button>
                {hasUndo && (
                  <button
                    type="button"
                    className={styles.promptActionBtn}
                    disabled={isPolishingPrompt}
                    onClick={() => onUndoPolishPrompt?.(field.key)}
                  >
                    {messages.composer.undoPromptAssist}
                  </button>
                )}
              </>
            )}
          </div>
        )}
      </div>
    );
  }

  if (field.widget === "text") {
    return (
      <div className={styles.fieldBlock}>
        {renderLabel()}
        <Input
          id={`f-${field.key}`}
          placeholder={fieldPlaceholder(recipeId, field)}
          value={typeof val === "string" ? val : ""}
          onChange={(e) => onChangeField(field.key, e.target.value)}
        />
      </div>
    );
  }

  if (field.widget === "resolution") {
    const wk = field.width_key || "width";
    const hk = field.height_key || "height";
    const w = Number(params[wk] ?? 1024);
    const h = Number(params[hk] ?? 1024);
    const uf = Number(params.upscale_factor ?? 1.0);
    const hasUpscale = Number.isFinite(uf) && uf > 1.01 && w > 0 && h > 0;
    const outW = hasUpscale ? Math.max(2, Math.round(w * uf) & ~1) : w;
    const outH = hasUpscale ? Math.max(2, Math.round(h * uf) & ~1) : h;
    const mpLabel =
      w > 0 && h > 0
        ? hasUpscale
          ? `→ ${outW}×${outH}`
          : `${((w * h) / 1_000_000).toFixed(2)} MP`
        : messages.composer.resolutionAutoNote;

    return (
      <div className={styles.fieldBlock}>
        {renderLabel(<span className={styles.metaRight}>{mpLabel}</span>)}
        <ResolutionField field={field} params={params} onChange={onPatchParams} />
      </div>
    );
  }

  if (field.widget === "seed") {
    const strVal = val === null || val === undefined ? "" : String(val);
    return (
      <div className={`${styles.fieldBlock} ${styles.fullSpan}`}>
        {renderLabel()}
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
              onChangeField(field.key, cleaned === "" ? null : Number(cleaned));
            }}
          />
          <Button
            variant="secondary"
            size="sm"
            iconOnly
            onClick={() =>
              onChangeField(field.key, Math.floor(Math.random() * 2_000_000_000))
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
              onClick={() => onChangeField(field.key, null)}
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
      <div className={`${styles.switchCard} ${styles.fullSpan}`}>
        <div className={styles.fieldHead}>
          <div className={styles.labelGroup}>
            <span className={styles.label}>{fieldLabel(recipeId, field)}</span>
            {desc && <HelpTip text={desc} />}
          </div>
          <Switch
            id={`f-${field.key}`}
            checked={Boolean(val)}
            onChange={(checked) => onChangeField(field.key, checked)}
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
    return (
      <div
        className={`${styles.fieldBlock} ${field.group === "primary" ? styles.fullSpan : ""}`}
      >
        {renderLabel()}
        <Select
          id={`f-${field.key}`}
          ariaLabel={fieldLabel(recipeId, field)}
          value={String(val ?? "")}
          options={opts}
          onChange={(next) => onChangeField(field.key, next)}
        />
      </div>
    );
  }

  const isInt = field.widget === "integer";
  const numVal = Number(val ?? field.default ?? 0);
  const rightMeta: ReactNode =
    field.key === "upscale_factor" && (!Number.isFinite(numVal) || numVal <= 1.01) ? (
      <span className={styles.metaRight}>{messages.composer.upscalerSkipped}</span>
    ) : undefined;
  return (
    <div className={styles.fieldBlock}>
      {renderLabel(rightMeta)}
      <NumberField
        id={`f-${field.key}`}
        value={numVal}
        defaultValue={Number(field.default ?? 0)}
        min={field.min}
        max={field.max}
        step={field.step ?? (isInt ? 1 : 0.05)}
        integer={isInt}
        onChange={(next) => onChangeField(field.key, next)}
      />
    </div>
  );
}
