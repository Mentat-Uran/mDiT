import type { FieldSpec } from "../client";
import { useI18n } from "../i18n";
import { Button, IconSwap, Tooltip } from "../ui";
import styles from "./ResolutionField.module.scss";

export interface ResolutionFieldProps {
  field: FieldSpec;
  params: Record<string, unknown>;
  onChange: (patch: Record<string, unknown>) => void;
}

export function ResolutionField({ field, params, onChange }: ResolutionFieldProps) {
  const { messages } = useI18n();
  const wk = field.width_key || "width";
  const hk = field.height_key || "height";
  const w = Number(params[wk] ?? 1024);
  const h = Number(params[hk] ?? 1024);
  const step = field.step ?? 16;
  const min = field.min ?? 64;
  const max = field.max ?? 8192;
  const presets = field.presets ?? [];

  const clampAxis = (raw: string, fallback: number) => {
    const parsed = parseInt(raw, 10);
    if (Number.isNaN(parsed)) return fallback;
    return Math.max(0, Math.min(max, parsed));
  };

  return (
    <div className={styles.wrap}>
      {presets.length > 0 && (
        <div className={styles.presets}>
          {presets.map((p) => {
            const active = w === p.width && h === p.height;
            return (
              <Tooltip
                key={`${p.label}-${p.width}x${p.height}`}
                content={`${p.width}×${p.height}`}
              >
                <button
                  type="button"
                  className={`${styles.chip} ${active ? styles.active : ""}`}
                  onClick={() => onChange({ [wk]: p.width, [hk]: p.height })}
                >
                  <strong>{p.label}</strong>
                  <span>{p.tag}</span>
                </button>
              </Tooltip>
            );
          })}
        </div>
      )}

      <div className={styles.whRow}>
        <label className={styles.dimBox} htmlFor={`f-${wk}`}>
          <span className={styles.dimPrefix}>{messages.common.width}</span>
          <input
            id={`f-${wk}`}
            type="number"
            className={styles.dimInput}
            min={min}
            max={max}
            step={step}
            value={w}
            onChange={(e) => onChange({ [wk]: clampAxis(e.target.value, w) })}
          />
        </label>

        <Button
          variant="ghost"
          size="xs"
          iconOnly
          onClick={() => onChange({ [wk]: h, [hk]: w })}
          title={messages.common.swapDimensions}
          aria-label={messages.common.swapDimensions}
        >
          <IconSwap size={13} />
        </Button>

        <label className={styles.dimBox} htmlFor={`f-${hk}`}>
          <span className={styles.dimPrefix}>{messages.common.height}</span>
          <input
            id={`f-${hk}`}
            type="number"
            className={styles.dimInput}
            min={min}
            max={max}
            step={step}
            value={h}
            onChange={(e) => onChange({ [hk]: clampAxis(e.target.value, h) })}
          />
        </label>
      </div>
    </div>
  );
}
