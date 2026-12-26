import { IconMinus, IconPlus } from "./Icons";
import styles from "./NumberField.module.scss";

export interface NumberFieldProps {
  id?: string;
  value: number;
  defaultValue?: number;
  min?: number;
  max?: number;
  step?: number;
  integer?: boolean;
  showSlider?: boolean;
  ariaLabel?: string;
  onChange: (value: number) => void;
}

function clampPrecision(val: number, step: number, integer: boolean): number {
  if (integer) return Math.round(val);
  const decimals = Math.max(0, (String(step).split(".")[1] || "").length, 2);
  return Number(val.toFixed(decimals));
}

export function NumberField({
  id,
  value,
  defaultValue = 0,
  min,
  max,
  step = 1,
  integer = false,
  showSlider = false,
  ariaLabel,
  onChange,
}: NumberFieldProps) {
  const safeVal = Number.isFinite(value) ? value : defaultValue;

  const commit = (raw: number) => {
    let next = clampPrecision(raw, step, integer);
    if (min !== undefined) next = Math.max(min, next);
    if (max !== undefined) next = Math.min(max, next);
    onChange(next);
  };

  const canDec = min === undefined || safeVal > min;
  const canInc = max === undefined || safeVal < max;
  const hasRange = showSlider && min !== undefined && max !== undefined && max > min;
  const pct = hasRange
    ? Math.max(0, Math.min(100, ((safeVal - min!) / (max! - min!)) * 100))
    : 0;

  return (
    <div className={styles.wrap}>
      <div className={styles.box}>
        <button
          type="button"
          className={styles.stepBtn}
          disabled={!canDec}
          tabIndex={-1}
          onClick={() => commit(safeVal - step)}
          aria-label="Decrease"
        >
          <IconMinus size={12} />
        </button>
        <input
          id={id}
          type="number"
          aria-label={ariaLabel}
          className={styles.input}
          min={min}
          max={max}
          step={step}
          value={safeVal}
          onChange={(e) => {
            const raw = e.target.value;
            if (raw === "") {
              onChange(defaultValue);
              return;
            }
            const parsed = integer ? parseInt(raw, 10) : parseFloat(raw);
            if (!Number.isNaN(parsed)) onChange(parsed);
          }}
        />
        <button
          type="button"
          className={styles.stepBtn}
          disabled={!canInc}
          tabIndex={-1}
          onClick={() => commit(safeVal + step)}
          aria-label="Increase"
        >
          <IconPlus size={12} />
        </button>
      </div>

      {hasRange && (
        <div className={styles.sliderRow}>
          <div className={styles.rangeTrack}>
            <div className={styles.rangeRail} />
            <div className={styles.rangeFill} style={{ width: `${pct}%` }} />
            <input
              type="range"
              className={styles.rangeInput}
              min={min}
              max={max}
              step={step}
              value={safeVal}
              tabIndex={-1}
              aria-hidden="true"
              onChange={(e) => commit(parseFloat(e.target.value))}
            />
          </div>
        </div>
      )}
    </div>
  );
}
