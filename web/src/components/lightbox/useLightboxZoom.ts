import { useEffect, useLayoutEffect, useRef, useState, type PointerEvent } from "react";
import type { OutputItem } from "../../client";
import {
  computeFlipStateFromRects,
  computeFlipTransformFromRects,
  measureUntransformedImageRect,
  prefersReducedMotion,
  type FlipRect,
} from "./flip";

const MIN_SCALE = 0.1;
const MAX_SCALE = 5.0;

export interface UseLightboxZoomOptions {
  mounted: boolean;
  isOpen: boolean;
  activeItem: OutputItem | null;
  getAnchorRect?: (item: OutputItem) => FlipRect | null;
  finishExit: () => void;
}

export function useLightboxZoom({
  mounted,
  isOpen,
  activeItem,
  getAnchorRect,
  finishExit,
}: UseLightboxZoomOptions) {
  const [scale, setScale] = useState(1);
  const [fitMode, setFitMode] = useState(true);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [flipping, setFlipping] = useState(false);

  const dragStart = useRef({ x: 0, y: 0, ox: 0, oy: 0 });
  const viewportRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement | HTMLVideoElement>(null);
  const fitModeRef = useRef(fitMode);
  fitModeRef.current = fitMode;
  const scaleRef = useRef(scale);
  scaleRef.current = scale;
  const activeAnimRef = useRef<Animation | null>(null);
  const pendingModeFromRectRef = useRef<FlipRect | null>(null);
  const prevFilenameRef = useRef<string>(activeItem?.filename ?? "");
  const getAnchorRectRef = useRef(getAnchorRect);
  getAnchorRectRef.current = getAnchorRect;

  const cancelActiveAnim = () => {
    const anim = activeAnimRef.current;
    if (anim) {
      activeAnimRef.current = null;
      anim.cancel();
    }
  };

  const resetInstant = () => {
    cancelActiveAnim();
    pendingModeFromRectRef.current = null;
    if (!fitMode) {
      fitModeRef.current = true;
      setFitMode(true);
    }
    if (scale !== 1) {
      scaleRef.current = 1;
      setScale(1);
    }
    if (offset.x !== 0 || offset.y !== 0) {
      setOffset({ x: 0, y: 0 });
    }
    if (dragging) setDragging(false);
  };

  // Synchronously reset zoom/pan on filename change so switching images while zoomed
  // never flashes a single frame of the next image at the old zoom level.
  const activeFilename = activeItem?.filename ?? "";
  if (prevFilenameRef.current !== activeFilename) {
    prevFilenameRef.current = activeFilename;
    resetInstant();
  }

  useEffect(() => () => cancelActiveAnim(), []);

  // Reset zoom/pan once Lightbox unmounts so reopening the same image starts in Fit mode.
  useEffect(() => {
    if (!mounted) {
      cancelActiveAnim();
      pendingModeFromRectRef.current = null;
      fitModeRef.current = true;
      scaleRef.current = 1;
      setFitMode(true);
      setScale(1);
      setOffset({ x: 0, y: 0 });
      setDragging(false);
      setFlipping(false);
    }
  }, [mounted]);

  const computeFitScale = () => {
    const img = imgRef.current;
    const elNatW = img ? (img instanceof HTMLImageElement ? img.naturalWidth : img.videoWidth) : 0;
    const elNatH = img ? (img instanceof HTMLImageElement ? img.naturalHeight : img.videoHeight) : 0;
    const natW = activeItem?.width || elNatW || 0;
    const natH = activeItem?.height || elNatH || 0;
    if (!natW || !natH) return 1;
    if (fitModeRef.current && img) {
      const renderedW = img.getBoundingClientRect().width;
      if (renderedW > 0) return renderedW / natW;
    }
    const stage = stageRef.current;
    const vp = viewportRef.current;
    const availW = stage ? stage.clientWidth : Math.max(1, (vp?.clientWidth ?? 0) - 64);
    const availH = stage ? stage.clientHeight : Math.max(1, (vp?.clientHeight ?? 0) - 48);
    if (availW <= 0 || availH <= 0) return 1;
    return Math.min(1, availW / natW, availH / natH);
  };

  const resetToFit = (animate = true) => {
    if (animate && !fitModeRef.current && imgRef.current) {
      const r = imgRef.current.getBoundingClientRect();
      pendingModeFromRectRef.current =
        r.width > 0 && r.height > 0
          ? { left: r.left, top: r.top, width: r.width, height: r.height }
          : null;
    } else {
      pendingModeFromRectRef.current = null;
    }
    cancelActiveAnim();
    fitModeRef.current = true;
    scaleRef.current = 1;
    setFitMode(true);
    setScale(1);
    setOffset({ x: 0, y: 0 });
  };

  const enterZoomedMode = (targetScale: number, resetOffset = false) => {
    if (fitModeRef.current) {
      const r = imgRef.current?.getBoundingClientRect();
      pendingModeFromRectRef.current =
        r && r.width > 0 && r.height > 0
          ? { left: r.left, top: r.top, width: r.width, height: r.height }
          : null;
      cancelActiveAnim();
      fitModeRef.current = false;
      scaleRef.current = targetScale;
      setFitMode(false);
      setScale(targetScale);
      setOffset({ x: 0, y: 0 });
      return;
    }
    cancelActiveAnim();
    scaleRef.current = targetScale;
    setScale(targetScale);
    if (resetOffset) setOffset({ x: 0, y: 0 });
  };

  const setNativeOneToOne = () => enterZoomedMode(1, true);

  const zoomBy = (factor: number) => {
    const base = fitModeRef.current ? computeFitScale() : scaleRef.current;
    const next = Math.max(MIN_SCALE, Math.min(MAX_SCALE, Number((base * factor).toFixed(4))));
    enterZoomedMode(next);
  };

  // Seamless Fit <-> Zoomed transition via WAAPI (immune to CSS layout-reattach drops).
  useLayoutEffect(() => {
    if (!mounted || !isOpen || !activeItem) return;
    const fromRect = pendingModeFromRectRef.current;
    pendingModeFromRectRef.current = null;
    if (!fromRect) return;

    const img = imgRef.current;
    const container = stageRef.current ?? viewportRef.current;
    if (!img || !container || prefersReducedMotion() || typeof img.animate !== "function") return;

    cancelActiveAnim();
    const baseRect = measureUntransformedImageRect(img, container, activeItem, fitMode);
    if (!baseRect) return;
    const startTransform = computeFlipTransformFromRects(baseRect, fromRect);
    if (!startTransform) return;

    const targetTransform = fitMode
      ? "translate3d(0px, 0px, 0) scale(1)"
      : `translate3d(${offset.x}px, ${offset.y}px, 0) scale(${scale})`;

    const anim = img.animate(
      [{ transform: startTransform }, { transform: targetTransform }],
      { duration: fitMode ? 180 : 140, easing: "cubic-bezier(0.16, 1, 0.3, 1)" },
    );
    activeAnimRef.current = anim;
    anim.onfinish = () => {
      if (activeAnimRef.current === anim) activeAnimRef.current = null;
    };
    anim.oncancel = () => {
      if (activeAnimRef.current === anim) activeAnimRef.current = null;
    };
  }, [fitMode]);

  // Shared-element FLIP zoom animation on open and reverse zoom on close via WAAPI.
  useLayoutEffect(() => {
    if (!mounted || !activeItem) return;
    pendingModeFromRectRef.current = null;
    const img = imgRef.current;
    const container = stageRef.current ?? viewportRef.current;
    if (!img || !container) return;

    const liveScreenRect = !isOpen ? img.getBoundingClientRect() : null;
    cancelActiveAnim();

    const anchor = getAnchorRectRef.current?.(activeItem) ?? null;
    const baseRect = anchor
      ? measureUntransformedImageRect(img, container, activeItem, fitMode)
      : null;
    const flipState =
      anchor && baseRect ? computeFlipStateFromRects(baseRect, anchor) : null;

    if (isOpen) {
      if (prefersReducedMotion() || typeof img.animate !== "function") {
        setFlipping(false);
        return;
      }
      setFlipping(true);
      const fromKey: Keyframe = flipState
        ? {
            transform: flipState.transform,
            ...(flipState.clipPath ? { clipPath: flipState.clipPath } : {}),
            opacity: 1,
          }
        : { transform: "scale(0.92)", opacity: 0 };
      const toKey: Keyframe = {
        transform: "translate3d(0px, 0px, 0) scale(1)",
        ...(flipState?.fullClipPath ? { clipPath: flipState.fullClipPath } : {}),
        opacity: 1,
      };
      const anim = img.animate([fromKey, toKey], {
        duration: 280,
        easing: "cubic-bezier(0.16, 1, 0.3, 1)",
        fill: "both",
      });
      activeAnimRef.current = anim;
      anim.onfinish = () => {
        if (activeAnimRef.current === anim) {
          activeAnimRef.current = null;
          anim.cancel();
          setFlipping(false);
        }
      };
      anim.oncancel = () => {
        if (activeAnimRef.current === anim) activeAnimRef.current = null;
      };
      return;
    }

    if (prefersReducedMotion() || typeof img.animate !== "function") return;

    const fallbackStart = fitMode
      ? "translate3d(0px, 0px, 0) scale(1)"
      : `translate3d(${offset.x}px, ${offset.y}px, 0) scale(${scale})`;
    const startTransform =
      baseRect && liveScreenRect && liveScreenRect.width > 0 && liveScreenRect.height > 0
        ? computeFlipTransformFromRects(baseRect, liveScreenRect) ?? fallbackStart
        : fallbackStart;

    const closeFrom: Keyframe = {
      transform: startTransform,
      ...(flipState?.fullClipPath ? { clipPath: flipState.fullClipPath } : {}),
      opacity: 1,
    };
    const closeTo: Keyframe = {
      transform: flipState?.transform ?? "scale(0.92)",
      ...(flipState?.clipPath ? { clipPath: flipState.clipPath } : {}),
      opacity: flipState ? 1 : 0,
    };

    const anim = img.animate([closeFrom, closeTo], {
      duration: 240,
      easing: "cubic-bezier(0.22, 1, 0.36, 1)",
      fill: "forwards",
    });
    activeAnimRef.current = anim;
    anim.onfinish = () => {
      if (activeAnimRef.current === anim) {
        activeAnimRef.current = null;
        finishExit();
      }
    };
  }, [mounted, isOpen]);

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (!isOpen || e.button !== 0 || fitMode) return;
    if (e.target !== imgRef.current) return;
    cancelActiveAnim();
    setDragging(true);
    dragStart.current = { x: e.clientX, y: e.clientY, ox: offset.x, oy: offset.y };
    e.currentTarget.setPointerCapture?.(e.pointerId);
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    setOffset({
      x: dragStart.current.ox + (e.clientX - dragStart.current.x),
      y: dragStart.current.oy + (e.clientY - dragStart.current.y),
    });
  };

  return {
    viewportRef,
    stageRef,
    imgRef,
    scale,
    fitMode,
    offset,
    dragging,
    flipping,
    zoomBy,
    resetToFit,
    resetInstant,
    setNativeOneToOne,
    handlePointerDown,
    handlePointerMove,
    stopDragging: () => setDragging(false),
  };
}
