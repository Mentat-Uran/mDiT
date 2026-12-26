import { useEffect, type AnimationEvent, type RefObject } from "react";

export interface FloatingPos {
  top: number;
  left: number;
  side: "bottom" | "top";
}

export function computeFloatingPos(
  anchor: DOMRect,
  panelW: number,
  panelH: number,
  opts: { align?: "start" | "end" | "center"; gap?: number; pad?: number } = {},
): FloatingPos {
  const { align = "start", gap = 6, pad = 8 } = opts;
  const vw = window.innerWidth;
  const vh = window.innerHeight;

  let rawLeft = anchor.left;
  if (align === "end") rawLeft = anchor.right - panelW;
  else if (align === "center") rawLeft = anchor.left + anchor.width / 2 - panelW / 2;

  const left = Math.max(pad, Math.min(rawLeft, vw - panelW - pad));
  const flipTop = vh - anchor.bottom < panelH + gap + pad && anchor.top > panelH + gap + pad;
  const top = flipTop
    ? Math.max(pad, anchor.top - panelH - gap)
    : Math.min(vh - panelH - pad, anchor.bottom + gap);

  return { top, left, side: flipTop ? "top" : "bottom" };
}

export function useFloatingDismiss(
  open: boolean,
  insideRefs: RefObject<HTMLElement | null>[],
  onClose: () => void,
  onReposition?: () => void,
) {
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const t = e.target as Node;
      if (insideRefs.some((r) => r.current?.contains(t))) return;
      onClose();
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    const onResize = () => onReposition?.();
    document.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    if (onReposition) window.addEventListener("resize", onResize);
    return () => {
      document.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
      if (onReposition) window.removeEventListener("resize", onResize);
    };
  }, [open, onClose, onReposition]);
}

export function handleExitAnimationEnd(
  e: AnimationEvent<HTMLElement>,
  open: boolean,
  finishExit: () => void,
) {
  if (!open && e.target === e.currentTarget && e.animationName.endsWith("-out")) {
    finishExit();
  }
}
