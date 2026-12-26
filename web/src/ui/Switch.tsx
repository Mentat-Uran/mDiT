import styles from "./Switch.module.scss";

export interface SwitchProps {
  id?: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  label?: string;
  disabled?: boolean;
}

export function Switch({
  id,
  checked,
  onChange,
  label,
  disabled = false,
}: SwitchProps) {
  return (
    <div
      className={`${styles.root} ${label ? styles.full : ""}`}
      onClick={() => !disabled && onChange(!checked)}
    >
      {label && <span className={styles.label}>{label}</span>}
      <button
        id={id}
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={label}
        disabled={disabled}
        className={`${styles.track} ${checked ? styles.checked : ""}`}
        onClick={(e) => {
          e.stopPropagation();
          if (!disabled) onChange(!checked);
        }}
      >
        <span className={styles.thumb} />
      </button>
    </div>
  );
}
