export interface FlipRect {
  left: number;
  top: number;
  width: number;
  height: number;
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
  const s = Math.max(
    0.02,
    Math.min(8, Math.min(anchorRect.width / baseRect.width, anchorRect.height / baseRect.height)),
  );
  return `translate3d(${dx.toFixed(2)}px, ${dy.toFixed(2)}px, 0) scale(${s.toFixed(5)})`;
}

/**
 * Measures an image element's exact untransformed layout rectangle in viewport coordinates,
 * with a deterministic stage-fit fallback before image decode completes.
 */
export function measureUntransformedImageRect(
  img: HTMLImageElement,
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
  const natW = naturalSize.width || img.naturalWidth || 0;
  const natH = naturalSize.height || img.naturalHeight || 0;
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
