import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
  type Ref,
  type RefObject,
} from "react";
import styles from "./ScrollArea.module.scss";

export type ScrollOrientation = "vertical" | "horizontal" | "both";

const MIN_THUMB_SIZE = 24;
const EDGE_REVEAL_PX = 16;

function assignRef<T>(ref: Ref<T> | undefined, value: T | null) {
  if (!ref) return;
  if (typeof ref === "function") ref(value);
  else (ref as { current: T | null }).current = value;
}

export interface OverlayScrollbarOptions {
  rootRef: RefObject<HTMLElement | null>;
  viewportRef: RefObject<HTMLElement | null>;
  contentRef?: RefObject<HTMLElement | null>;
  orientation?: ScrollOrientation;
  autoHideDelay?: number;
  wheelToHorizontal?: boolean;
  bottomInset?: number;
}

export interface OverlayScrollbarController {
  hasY: boolean;
  hasX: boolean;
  visibleY: boolean;
  visibleX: boolean;
  draggingAxis: "y" | "x" | null;
  trackYRef: RefObject<HTMLDivElement | null>;
  thumbYRef: RefObject<HTMLDivElement | null>;
  trackXRef: RefObject<HTMLDivElement | null>;
  thumbXRef: RefObject<HTMLDivElement | null>;
  sync: () => void;
  onScroll: () => void;
  onRootPointerMove: (e: ReactPointerEvent<HTMLElement>) => void;
  onTrackEnter: (axis: "y" | "x") => void;
  onTrackLeave: (axis: "y" | "x") => void;
  onTrackMouseDown: (axis: "y" | "x", e: ReactMouseEvent<HTMLDivElement>) => void;
  onThumbMouseDown: (axis: "y" | "x", e: ReactMouseEvent<HTMLDivElement>) => void;
}

export function useOverlayScrollbar({
  rootRef,
  viewportRef,
  contentRef,
  orientation = "vertical",
  autoHideDelay = 900,
  wheelToHorizontal = orientation === "horizontal",
  bottomInset = 0,
}: OverlayScrollbarOptions): OverlayScrollbarController {
  const allowY = orientation === "vertical" || orientation === "both";
  const allowX = orientation === "horizontal" || orientation === "both";

  const [hasY, setHasY] = useState(false);
  const [hasX, setHasX] = useState(false);
  const [visibleY, setVisibleY] = useState(false);
  const [visibleX, setVisibleX] = useState(false);
  const [draggingAxis, setDraggingAxis] = useState<"y" | "x" | null>(null);

  const trackYRef = useRef<HTMLDivElement | null>(null);
  const thumbYRef = useRef<HTMLDivElement | null>(null);
  const trackXRef = useRef<HTMLDivElement | null>(null);
  const thumbXRef = useRef<HTMLDivElement | null>(null);

  const hideTimerY = useRef<number | null>(null);
  const hideTimerX = useRef<number | null>(null);
  const hoverTrackRef = useRef<{ y: boolean; x: boolean }>({ y: false, x: false });
  const draggingRef = useRef<"y" | "x" | null>(null);
  const dragCleanupRef = useRef<(() => void) | null>(null);
  const lastScrollRef = useRef<{ top: number; left: number }>({ top: 0, left: 0 });
  const metricsRef = useRef({
    hasY: false,
    hasX: false,
    thumbH: 0,
    thumbW: 0,
    appliedThumbH: -1,
    appliedThumbY: -1,
    appliedThumbW: -1,
    appliedThumbX: -1,
    maxScrollY: 0,
    maxScrollX: 0,
  });

  const clearTimer = useCallback((axis: "y" | "x") => {
    const ref = axis === "y" ? hideTimerY : hideTimerX;
    if (ref.current !== null) {
      window.clearTimeout(ref.current);
      ref.current = null;
    }
  }, []);

  const scheduleHide = useCallback(
    (axis: "y" | "x") => {
      clearTimer(axis);
      if (hoverTrackRef.current[axis] || draggingRef.current === axis) return;
      const ref = axis === "y" ? hideTimerY : hideTimerX;
      ref.current = window.setTimeout(() => {
        ref.current = null;
        if (hoverTrackRef.current[axis] || draggingRef.current === axis) return;
        if (axis === "y") setVisibleY(false);
        else setVisibleX(false);
      }, autoHideDelay);
    },
    [autoHideDelay, clearTimer],
  );

  const reveal = useCallback(
    (axis: "y" | "x", keepOpen = false) => {
      if (axis === "y") setVisibleY(true);
      else setVisibleX(true);
      if (keepOpen) clearTimer(axis);
      else scheduleHide(axis);
    },
    [clearTimer, scheduleHide],
  );

  const sync = useCallback(() => {
    const vp = viewportRef.current;
    if (!vp) return;

    const maxScrollY = Math.max(0, vp.scrollHeight - vp.clientHeight);
    const maxScrollX = Math.max(0, vp.scrollWidth - vp.clientWidth);
    const nextHasY = allowY && maxScrollY > 1;
    const nextHasX = allowX && maxScrollX > 1;

    setHasY(nextHasY);
    setHasX(nextHasX);

    if (!nextHasY) {
      clearTimer("y");
      setVisibleY(false);
    }
    if (!nextHasX) {
      clearTimer("x");
      setVisibleX(false);
    }

    let thumbH = 0;
    let appliedThumbH = -1;
    let appliedThumbY = -1;
    if (nextHasY) {
      const trackH =
        trackYRef.current?.clientHeight ||
        Math.max(0, vp.clientHeight - 6 - (nextHasX ? 9 : 0) - bottomInset);
      if (trackH > 0) {
        thumbH = Math.max(
          MIN_THUMB_SIZE,
          Math.min(trackH, Math.round((vp.clientHeight / vp.scrollHeight) * trackH)),
        );
        const maxThumbY = Math.max(0, trackH - thumbH);
        const thumbY =
          maxScrollY > 0
            ? Math.max(0, Math.min(maxThumbY, (vp.scrollTop / maxScrollY) * maxThumbY))
            : 0;
        if (thumbYRef.current) {
          if (metricsRef.current.appliedThumbH !== thumbH) {
            thumbYRef.current.style.height = `${thumbH}px`;
          }
          if (metricsRef.current.appliedThumbY !== thumbY) {
            thumbYRef.current.style.transform = `translate3d(0, ${thumbY}px, 0)`;
          }
          appliedThumbH = thumbH;
          appliedThumbY = thumbY;
        }
      }
    }

    let thumbW = 0;
    let appliedThumbW = -1;
    let appliedThumbX = -1;
    if (nextHasX) {
      const trackW =
        trackXRef.current?.clientWidth ||
        Math.max(0, vp.clientWidth - 6 - (nextHasY ? 9 : 0));
      if (trackW > 0) {
        thumbW = Math.max(
          MIN_THUMB_SIZE,
          Math.min(trackW, Math.round((vp.clientWidth / vp.scrollWidth) * trackW)),
        );
        const maxThumbX = Math.max(0, trackW - thumbW);
        const thumbX =
          maxScrollX > 0
            ? Math.max(0, Math.min(maxThumbX, (vp.scrollLeft / maxScrollX) * maxThumbX))
            : 0;
        if (thumbXRef.current) {
          if (metricsRef.current.appliedThumbW !== thumbW) {
            thumbXRef.current.style.width = `${thumbW}px`;
          }
          if (metricsRef.current.appliedThumbX !== thumbX) {
            thumbXRef.current.style.transform = `translate3d(${thumbX}px, 0, 0)`;
          }
          appliedThumbW = thumbW;
          appliedThumbX = thumbX;
        }
      }
    }

    metricsRef.current = {
      hasY: nextHasY,
      hasX: nextHasX,
      thumbH,
      thumbW,
      appliedThumbH,
      appliedThumbY,
      appliedThumbW,
      appliedThumbX,
      maxScrollY,
      maxScrollX,
    };
  }, [allowX, allowY, bottomInset, clearTimer, viewportRef]);

  useLayoutEffect(() => {
    sync();
  }, [sync, hasY, hasX]);

  useEffect(() => {
    const vp = viewportRef.current;
    const content = contentRef?.current;
    if (!vp) return;

    sync();

    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(() => sync());
      ro.observe(vp);
      if (content) ro.observe(content);
    }

    const onWinResize = () => sync();
    window.addEventListener("resize", onWinResize);
    return () => {
      ro?.disconnect();
      window.removeEventListener("resize", onWinResize);
    };
  }, [contentRef, sync, viewportRef]);

  useEffect(() => {
    if (orientation !== "horizontal" || !wheelToHorizontal) return;
    const vp = viewportRef.current;
    if (!vp) return;

    const onWheel = (e: WheelEvent) => {
      if (e.ctrlKey || Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
      if (vp.scrollWidth <= vp.clientWidth + 1) return;
      e.preventDefault();
      vp.scrollLeft += e.deltaY;
    };

    vp.addEventListener("wheel", onWheel, { passive: false });
    return () => vp.removeEventListener("wheel", onWheel);
  }, [orientation, viewportRef, wheelToHorizontal]);

  useEffect(() => {
    return () => {
      clearTimer("y");
      clearTimer("x");
      dragCleanupRef.current?.();
    };
  }, [clearTimer]);

  const onScroll = useCallback(() => {
    const vp = viewportRef.current;
    if (!vp) return;
    sync();
    const dy = Math.abs(vp.scrollTop - lastScrollRef.current.top);
    const dx = Math.abs(vp.scrollLeft - lastScrollRef.current.left);
    lastScrollRef.current = { top: vp.scrollTop, left: vp.scrollLeft };

    if (metricsRef.current.hasY && (dy > 0 || !metricsRef.current.hasX)) {
      reveal("y");
    }
    if (metricsRef.current.hasX && (dx > 0 || !metricsRef.current.hasY)) {
      reveal("x");
    }
  }, [reveal, sync, viewportRef]);

  const onRootPointerMove = useCallback(
    (e: ReactPointerEvent<HTMLElement>) => {
      if (draggingRef.current) return;
      if (!metricsRef.current.hasY && !metricsRef.current.hasX) return;
      const root = rootRef.current;
      if (!root) return;
      const rect = root.getBoundingClientRect();
      if (
        metricsRef.current.hasY &&
        rect.right - e.clientX <= EDGE_REVEAL_PX &&
        e.clientX <= rect.right + 4
      ) {
        reveal("y");
      }
      if (
        metricsRef.current.hasX &&
        rect.bottom - e.clientY <= EDGE_REVEAL_PX &&
        e.clientY <= rect.bottom + 4
      ) {
        reveal("x");
      }
    },
    [reveal, rootRef],
  );

  const onTrackEnter = useCallback(
    (axis: "y" | "x") => {
      hoverTrackRef.current[axis] = true;
      reveal(axis, true);
    },
    [reveal],
  );

  const onTrackLeave = useCallback(
    (axis: "y" | "x") => {
      hoverTrackRef.current[axis] = false;
      scheduleHide(axis);
    },
    [scheduleHide],
  );

  const onTrackMouseDown = useCallback(
    (axis: "y" | "x", e: ReactMouseEvent<HTMLDivElement>) => {
      if (e.button !== 0 || e.target !== e.currentTarget) return;
      e.preventDefault();
      const vp = viewportRef.current;
      if (!vp) return;
      sync();

      const rect = e.currentTarget.getBoundingClientRect();
      const thumbLen =
        axis === "y" ? metricsRef.current.thumbH : metricsRef.current.thumbW;
      const trackLen = axis === "y" ? rect.height : rect.width;
      const maxScroll =
        axis === "y" ? metricsRef.current.maxScrollY : metricsRef.current.maxScrollX;
      const trackTravel = Math.max(1, trackLen - thumbLen);
      const clickPos =
        (axis === "y" ? e.clientY - rect.top : e.clientX - rect.left) - thumbLen / 2;
      const target = Math.max(
        0,
        Math.min(maxScroll, (clickPos / trackTravel) * maxScroll),
      );

      if (typeof vp.scrollTo === "function") {
        vp.scrollTo({ [axis === "y" ? "top" : "left"]: target, behavior: "smooth" });
      } else if (axis === "y") {
        vp.scrollTop = target;
      } else {
        vp.scrollLeft = target;
      }
      reveal(axis);
    },
    [reveal, sync, viewportRef],
  );

  const onThumbMouseDown = useCallback(
    (axis: "y" | "x", e: ReactMouseEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();
      const vp = viewportRef.current;
      if (!vp) return;
      sync();

      const startClient = axis === "y" ? e.clientY : e.clientX;
      const startScroll = axis === "y" ? vp.scrollTop : vp.scrollLeft;
      const trackEl = axis === "y" ? trackYRef.current : trackXRef.current;
      const trackLen =
        axis === "y"
          ? trackEl?.clientHeight || vp.clientHeight
          : trackEl?.clientWidth || vp.clientWidth;
      const thumbLen =
        axis === "y" ? metricsRef.current.thumbH : metricsRef.current.thumbW;
      const maxScroll =
        axis === "y" ? metricsRef.current.maxScrollY : metricsRef.current.maxScrollX;
      const trackTravel = Math.max(1, trackLen - thumbLen);

      draggingRef.current = axis;
      setDraggingAxis(axis);
      reveal(axis, true);

      const prevSelect = document.body.style.userSelect;
      document.body.style.userSelect = "none";

      const onMove = (ev: MouseEvent) => {
        const delta = (axis === "y" ? ev.clientY : ev.clientX) - startClient;
        const next = Math.max(
          0,
          Math.min(maxScroll, startScroll + (delta / trackTravel) * maxScroll),
        );
        if (axis === "y") vp.scrollTop = next;
        else vp.scrollLeft = next;
        sync();
      };

      const cleanup = () => {
        draggingRef.current = null;
        setDraggingAxis(null);
        document.body.style.userSelect = prevSelect;
        window.removeEventListener("mousemove", onMove);
        window.removeEventListener("mouseup", onUp);
        dragCleanupRef.current = null;
      };

      const onUp = () => {
        cleanup();
        scheduleHide(axis);
      };

      dragCleanupRef.current = cleanup;
      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", onUp);
    },
    [reveal, scheduleHide, sync, viewportRef],
  );

  return {
    hasY,
    hasX,
    visibleY,
    visibleX,
    draggingAxis,
    trackYRef,
    thumbYRef,
    trackXRef,
    thumbXRef,
    sync,
    onScroll,
    onRootPointerMove,
    onTrackEnter,
    onTrackLeave,
    onTrackMouseDown,
    onThumbMouseDown,
  };
}

export interface ScrollbarTracksProps {
  controller: OverlayScrollbarController;
  bottomInset?: number;
}

export function ScrollbarTracks({ controller, bottomInset = 0 }: ScrollbarTracksProps) {
  const {
    hasY,
    hasX,
    visibleY,
    visibleX,
    draggingAxis,
    trackYRef,
    thumbYRef,
    trackXRef,
    thumbXRef,
    onTrackEnter,
    onTrackLeave,
    onTrackMouseDown,
    onThumbMouseDown,
  } = controller;

  const bothAxes = hasY && hasX;

  return (
    <>
      {hasY && (
        <div
          ref={trackYRef}
          aria-hidden="true"
          data-scrollbar="vertical"
          data-visible={visibleY || draggingAxis === "y" ? "true" : "false"}
          className={[
            styles.trackY,
            visibleY ? styles.visible : "",
            draggingAxis === "y" ? styles.dragging : "",
            bothAxes ? styles.withCorner : "",
          ]
            .filter(Boolean)
            .join(" ")}
          style={
            bottomInset > 0 && !bothAxes ? { bottom: 3 + bottomInset } : undefined
          }
          onMouseEnter={() => onTrackEnter("y")}
          onMouseLeave={() => onTrackLeave("y")}
          onMouseDown={(e) => onTrackMouseDown("y", e)}
        >
          <div
            ref={thumbYRef}
            data-scrollbar-thumb="vertical"
            className={styles.thumbY}
            onMouseDown={(e) => onThumbMouseDown("y", e)}
          />
        </div>
      )}

      {hasX && (
        <div
          ref={trackXRef}
          aria-hidden="true"
          data-scrollbar="horizontal"
          data-visible={visibleX || draggingAxis === "x" ? "true" : "false"}
          className={[
            styles.trackX,
            visibleX ? styles.visible : "",
            draggingAxis === "x" ? styles.dragging : "",
            bothAxes ? styles.withCorner : "",
          ]
            .filter(Boolean)
            .join(" ")}
          onMouseEnter={() => onTrackEnter("x")}
          onMouseLeave={() => onTrackLeave("x")}
          onMouseDown={(e) => onTrackMouseDown("x", e)}
        >
          <div
            ref={thumbXRef}
            data-scrollbar-thumb="horizontal"
            className={styles.thumbX}
            onMouseDown={(e) => onThumbMouseDown("x", e)}
          />
        </div>
      )}
    </>
  );
}

export interface ScrollAreaProps {
  orientation?: ScrollOrientation;
  autoHideDelay?: number;
  wheelToHorizontal?: boolean;
  className?: string;
  viewportClassName?: string;
  contentClassName?: string;
  viewportRef?: Ref<HTMLDivElement>;
  style?: CSSProperties;
  children: ReactNode;
}

export function ScrollArea({
  orientation = "vertical",
  autoHideDelay = 900,
  wheelToHorizontal = orientation === "horizontal",
  className = "",
  viewportClassName = "",
  contentClassName = "",
  viewportRef: externalViewportRef,
  style,
  children,
}: ScrollAreaProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const internalViewportRef = useRef<HTMLDivElement | null>(null);
  const contentRef = useRef<HTMLDivElement | null>(null);

  const setViewportEl = useCallback(
    (el: HTMLDivElement | null) => {
      internalViewportRef.current = el;
      assignRef(externalViewportRef, el);
    },
    [externalViewportRef],
  );

  const controller = useOverlayScrollbar({
    rootRef,
    viewportRef: internalViewportRef,
    contentRef,
    orientation,
    autoHideDelay,
    wheelToHorizontal,
  });

  const orientClass =
    orientation === "horizontal"
      ? styles.horizontal
      : orientation === "both"
        ? styles.both
        : styles.vertical;

  return (
    <div
      ref={rootRef}
      style={style}
      className={[styles.root, orientClass, className].filter(Boolean).join(" ")}
      onPointerMove={controller.onRootPointerMove}
    >
      <div
        ref={setViewportEl}
        className={[styles.viewport, viewportClassName].filter(Boolean).join(" ")}
        onScroll={controller.onScroll}
      >
        <div
          ref={contentRef}
          className={[styles.content, contentClassName].filter(Boolean).join(" ")}
        >
          {children}
        </div>
      </div>
      <ScrollbarTracks controller={controller} />
    </div>
  );
}
