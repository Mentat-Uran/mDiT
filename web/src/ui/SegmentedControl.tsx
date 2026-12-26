import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { Tooltip } from "./Tooltip";
import styles from "./SegmentedControl.module.scss";

export interface SegmentOption<T extends string> {
  value: T;
  label: string;
  icon?: ReactNode;
  title?: string;
}

export interface SegmentedControlProps<T extends string> {
  value: T;
  options: SegmentOption<T>[];
  fullWidth?: boolean;
  ariaLabel?: string;
  onChange: (value: T) => void;
}

export function SegmentedControl<T extends string>({
  value,
  options,
  fullWidth = false,
  ariaLabel,
  onChange,
}: SegmentedControlProps<T>) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const itemRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const [indicator, setIndicator] = useState<{ left: number; width: number; animated: boolean }>({
    left: 0,
    width: 0,
    animated: false,
  });

  const activeIdx = options.findIndex((o) => o.value === value);

  const measure = useCallback(
    (animate: boolean) => {
      const btn = activeIdx >= 0 ? itemRefs.current[activeIdx] : null;
      if (!btn || btn.offsetWidth <= 0) {
        setIndicator((prev) => (prev.width === 0 ? prev : { left: 0, width: 0, animated: false }));
        return;
      }
      const nextLeft = btn.offsetLeft;
      const nextWidth = btn.offsetWidth;
      setIndicator((prev) => ({
        left: nextLeft,
        width: nextWidth,
        animated: animate && prev.width > 0,
      }));
    },
    [activeIdx],
  );

  useLayoutEffect(() => {
    measure(true);
  }, [measure, options.length]);

  useEffect(() => {
    const root = rootRef.current;
    if (!root || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => measure(false));
    ro.observe(root);
    return () => ro.disconnect();
  }, [measure]);

  const hasIndicator = indicator.width > 0;

  return (
    <div
      ref={rootRef}
      role="radiogroup"
      aria-label={ariaLabel}
      className={[
        styles.root,
        fullWidth ? styles.fullWidth : "",
        hasIndicator ? styles.hasIndicator : "",
      ]
        .filter(Boolean)
        .join(" ")}
    >
      {hasIndicator && (
        <span
          aria-hidden="true"
          className={`${styles.indicator} ${indicator.animated ? styles.indicatorAnimated : ""}`}
          style={{
            width: indicator.width,
            transform: `translate3d(${indicator.left}px, 0, 0)`,
          }}
        />
      )}
      {options.map((opt, idx) => {
        const active = opt.value === value;
        const btn = (
          <button
            ref={(el) => {
              itemRefs.current[idx] = el;
            }}
            type="button"
            role="radio"
            aria-checked={active}
            className={`${styles.item} ${active ? styles.active : ""}`}
            onClick={() => onChange(opt.value)}
          >
            {opt.icon}
            <span>{opt.label}</span>
          </button>
        );
        return (
          <Tooltip key={opt.value} content={opt.title}>
            {btn}
          </Tooltip>
        );
      })}
    </div>
  );
}
