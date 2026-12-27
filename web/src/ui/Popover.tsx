import { useCallback, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import {
  computeFloatingPos,
  handleExitAnimationEnd,
  useFloatingDismiss,
  type FloatingPos,
} from "./floating";
import { useAnimatedPresence } from "./useAnimatedPresence";
import styles from "./Popover.module.scss";

export interface PopoverProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  trigger: ReactNode;
  children: ReactNode;
  align?: "start" | "end";
  width?: number;
  paddingless?: boolean;
}

export function Popover({
  open,
  onOpenChange,
  trigger,
  children,
  align = "end",
  width = 320,
  paddingless = false,
}: PopoverProps) {
  const { mounted, state, finishExit } = useAnimatedPresence(open, 220);
  const anchorRef = useRef<HTMLDivElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState<FloatingPos>({ top: 0, left: 0, side: "bottom" });

  const updatePos = useCallback(() => {
    const el = anchorRef.current;
    if (!el) return;
    const w = Math.min(width, window.innerWidth - 16);
    const estH = panelRef.current?.offsetHeight || 260;
    setPos(computeFloatingPos(el.getBoundingClientRect(), w, estH, { align, gap: 8 }));
  }, [align, width]);

  useLayoutEffect(() => {
    if (open) updatePos();
  }, [open, updatePos]);

  const close = useCallback(() => onOpenChange(false), [onOpenChange]);
  useFloatingDismiss(open, [anchorRef, panelRef], close, updatePos);

  return (
    <div ref={anchorRef} className={styles.anchor}>
      {trigger}
      {mounted &&
        createPortal(
          <div
            ref={panelRef}
            data-side={pos.side}
            data-state={state}
            className={`${styles.panel} ${paddingless ? styles.paddingless : ""}`}
            style={{
              top: pos.top,
              left: pos.left,
              width: Math.min(width, window.innerWidth - 16),
            }}
            onAnimationEnd={(e) => handleExitAnimationEnd(e, open, finishExit)}
          >
            {children}
          </div>,
          document.body,
        )}
    </div>
  );
}
