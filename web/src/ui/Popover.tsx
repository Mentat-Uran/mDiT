import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { useAnimatedPresence } from "./useAnimatedPresence";
import styles from "./Popover.module.scss";

export interface PopoverProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  trigger: ReactNode;
  children: ReactNode;
  align?: "start" | "end";
  width?: number;
}

export function Popover({
  open,
  onOpenChange,
  trigger,
  children,
  align = "end",
  width = 320,
}: PopoverProps) {
  const { mounted, state } = useAnimatedPresence(open, 150);
  const anchorRef = useRef<HTMLDivElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState<{ top: number; left: number; side: "bottom" | "top" }>({
    top: 0,
    left: 0,
    side: "bottom",
  });

  const updatePos = () => {
    const el = anchorRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const w = Math.min(width, window.innerWidth - 16);
    const left =
      align === "end"
        ? Math.max(8, Math.min(rect.right - w, window.innerWidth - w - 8))
        : Math.max(8, Math.min(rect.left, window.innerWidth - w - 8));
    const estH = panelRef.current?.offsetHeight || 260;
    const flipTop =
      window.innerHeight - rect.bottom < estH + 12 && rect.top > estH + 12;
    const top = flipTop ? Math.max(8, rect.top - estH - 8) : rect.bottom + 8;
    setPos({ top, left, side: flipTop ? "top" : "bottom" });
  };

  useLayoutEffect(() => {
    if (open) updatePos();
  }, [open, width]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (anchorRef.current?.contains(target) || panelRef.current?.contains(target)) {
        return;
      }
      onOpenChange(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onOpenChange(false);
    };
    document.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    window.addEventListener("resize", updatePos);
    return () => {
      document.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", updatePos);
    };
  }, [open, onOpenChange]);

  return (
    <div ref={anchorRef} style={{ display: "inline-flex" }}>
      {trigger}
      {mounted &&
        createPortal(
          <div
            ref={panelRef}
            data-side={pos.side}
            data-state={state}
            className={styles.panel}
            style={{
              top: pos.top,
              left: pos.left,
              width: Math.min(width, window.innerWidth - 16),
            }}
          >
            {children}
          </div>,
          document.body,
        )}
    </div>
  );
}
