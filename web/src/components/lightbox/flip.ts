export interface FlipRect {
  left: number;
  top: number;
  width: number;
  height: number;
  fit?: "contain" | "cover";
  borderRadius?: number;
}

export interface FlipKeyframeState {
  transform: string;
  clipPath?: string;
  fullClipPath?: string;
}

export function prefersReducedMotion(): boolean {
  try {
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  } catch {
    return false;
  }
}

/**
 * Computes the exact `translate3d + scale` transform (around `transform-origin: 50% 50%`)
 * that maps an element's untransformed `baseRect` pixel-for-pixel onto `anchorRect`.
 */
export function computeFlipTransformFromRects(
  baseRect: FlipRect,
  anchorRect: FlipRect,
): string | null {
  return computeFlipStateFromRects(baseRect, anchorRect)?.transform ?? null;
}

/**
 * Computes transform + optional `clip-path` so both `object-fit: contain` (preview)
 * and `object-fit: cover` (square gallery cards) animate seamlessly without aspect-ratio snap.
 */
export function computeFlipStateFromRects(
  baseRect: FlipRect,
  anchorRect: FlipRect,
): FlipKeyframeState | null {
  if (
    baseRect.width <= 0 ||
    baseRect.height <= 0 ||
    anchorRect.width <= 0 ||
    anchorRect.height <= 0
  ) {
    return null;
  }
  const baseCx = baseRect.left + baseRect.width / 2;
  const baseCy = baseRect.top + baseRect.height / 2;
  const anchorCx = anchorRect.left + anchorRect.width / 2;
  const anchorCy = anchorRect.top + anchorRect.height / 2;
  const dx = anchorCx - baseCx;
  const dy = anchorCy - baseCy;

  if (anchorRect.fit === "cover") {
    const s = Math.max(
      0.02,
      Math.min(8, Math.max(anchorRect.width / baseRect.width, anchorRect.height / baseRect.height)),
    );
    const scaledW = baseRect.width * s;
    const scaledH = baseRect.height * s;
    const insetX = Math.max(0, ((scaledW - anchorRect.width) / 2) / scaledW) * 100;
    const insetY = Math.max(0, ((scaledH - anchorRect.height) / 2) / scaledH) * 100;
    const r = Math.min(
      (anchorRect.borderRadius ?? 10) / s,
      baseRect.width / 2,
      baseRect.height / 2,
    );
    return {
      transform: `translate3d(${dx.toFixed(2)}px, ${dy.toFixed(2)}px, 0) scale(${s.toFixed(5)})`,
      clipPath: `inset(${insetY.toFixed(3)}% ${insetX.toFixed(3)}% ${insetY.toFixed(3)}% ${insetX.toFixed(3)}% round ${r.toFixed(1)}px ${r.toFixed(1)}px 0px 0px)`,
      fullClipPath: "inset(0% 0% 0% 0% round 8px 8px 8px 8px)",
    };
  }

  const s = Math.max(
    0.02,
    Math.min(8, Math.min(anchorRect.width / baseRect.width, anchorRect.height / baseRect.height)),
  );
  return {
    transform: `translate3d(${dx.toFixed(2)}px, ${dy.toFixed(2)}px, 0) scale(${s.toFixed(5)})`,
  };
}

/**
 * Measures an image element's exact untransformed layout rectangle in viewport coordinates,
 * with a deterministic stage-fit fallback before image decode completes.
 */
export function measureUntransformedImageRect(
  img: HTMLImageElement | HTMLVideoElement,
  container: HTMLElement,
  naturalSize: { width?: number | null; height?: number | null },
  inFitMode: boolean,
): FlipRect | null {
  const prevTransform = img.style.transform;
  const prevTransition = img.style.transition;
  img.style.transition = "none";
  img.style.transform = "none";
  const rect = img.getBoundingClientRect();
  img.style.transform = prevTransform;
  img.style.transition = prevTransition;
  if (rect.width > 0 && rect.height > 0) {
    return { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
  }

  const stageRect = container.getBoundingClientRect();
  if (stageRect.width <= 0 || stageRect.height <= 0) return null;
  const elNatW = img instanceof HTMLImageElement ? img.naturalWidth : img.videoWidth;
  const elNatH = img instanceof HTMLImageElement ? img.naturalHeight : img.videoHeight;
  const natW = naturalSize.width || elNatW || 0;
  const natH = naturalSize.height || elNatH || 0;
  if (natW <= 0 || natH <= 0) return null;
  const k = inFitMode ? Math.min(1, stageRect.width / natW, stageRect.height / natH) : 1;
  const w = natW * k;
  const h = natH * k;
  return {
    left: stageRect.left + (stageRect.width - w) / 2,
    top: stageRect.top + (stageRect.height - h) / 2,
    width: w,
    height: h,
  };
}
