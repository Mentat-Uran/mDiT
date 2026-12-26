import { useEffect, useState } from "react";
import { Tooltip } from "./Tooltip";
import styles from "./ResizeHandle.module.scss";

export interface ResizeHandleProps {
  value: number;
  min: number;
  max: number;
  label: string;
  onResize: (next: number) => void;
  onReset?: () => void;
  onResizingChange?: (resizing: boolean) => void;
}

export function ResizeHandle({
  value,
  min,
  max,
  label,
  onResize,
  onReset,
  onResizingChange,
}: ResizeHandleProps) {
  const [resizing, setResizing] = useState(false);

  useEffect(() => {
    onResizingChange?.(resizing);
  }, [resizing, onResizingChange]);

  useEffect(() => {
    if (!resizing) return;
    const prevCursor = document.body.style.cursor;
    const prevSelect = document.body.style.userSelect;
    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";

    const onMove = (e: MouseEvent) => {
      onResize(Math.max(min, Math.min(max, Math.round(e.clientX))));
    };
    const onUp = () => setResizing(false);

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      document.body.style.cursor = prevCursor;
      document.body.style.userSelect = prevSelect;
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [resizing, min, max, onResize]);

  return (
    <Tooltip content={label}>
      <div
        role="separator"
        aria-orientation="vertical"
        aria-label={label}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={value}
        tabIndex={0}
        className={`${styles.handle} ${resizing ? styles.active : ""}`}
        onMouseDown={(e) => {
          if (e.button !== 0) return;
          e.preventDefault();
          setResizing(true);
        }}
        onDoubleClick={() => onReset?.()}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft") {
            e.preventDefault();
            onResize(Math.max(min, value - 16));
          } else if (e.key === "ArrowRight") {
            e.preventDefault();
            onResize(Math.min(max, value + 16));
          } else if (e.key === "Home") {
            e.preventDefault();
            onReset?.();
          }
        }}
      />
    </Tooltip>
  );
}
