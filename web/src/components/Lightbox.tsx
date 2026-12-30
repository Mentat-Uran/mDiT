import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  findGroupForFilename,
  flattenBatchNavOrder,
  groupOutputsIntoBatches,
} from "../batchGroups";
import type { MditClient, OutputItem, OutputMetaPatch } from "../client";
import type { PushToast } from "../hooks/useToasts";
import { isVideoOutput, resolveApiUrl, videoPosterUrl } from "../client";
import { useI18n } from "../i18n";
import {
  IconChevronLeft,
  IconChevronRight,
  Tooltip,
  useAnimatedPresence,
} from "../ui";
import type { FlipRect } from "./lightbox/flip";
import { LightboxInspector } from "./lightbox/LightboxInspector";
import { LightboxToolbar } from "./lightbox/LightboxToolbar";
import { useLightboxZoom } from "./lightbox/useLightboxZoom";
import styles from "./Lightbox.module.scss";

export {
  computeFlipStateFromRects,
  computeFlipTransformFromRects,
  type FlipRect,
} from "./lightbox/flip";

export interface LightboxProps {
  open?: boolean;
  baseUrl: string;
  items: OutputItem[];
  current: OutputItem | null;
  client?: MditClient;
  canTranslate?: boolean;
  onToast?: PushToast;
  getAnchorRect?: (item: OutputItem) => FlipRect | null;
  onMountedChange?: (mounted: boolean) => void;
  onSelect: (item: OutputItem) => void;
  onClose: () => void;
  onCopy: (item: OutputItem) => void;
  onSaveAs: (item: OutputItem) => void;
  onDelete: (item: OutputItem) => Promise<void>;
  onUpdateOutputMeta?: (filename: string, patch: OutputMetaPatch) => Promise<void>;
  onReuseParams: (item: OutputItem) => void;
  onCopyText: (label: string, text: string) => void;
}

const CLOSE_FALLBACK_MS = 380;

export function Lightbox({
  open = true,
  baseUrl,
  items,
  current,
  client,
  canTranslate = false,
  onToast,
  getAnchorRect,
  onMountedChange,
  onSelect,
  onClose,
  onCopy,
  onSaveAs,
  onDelete,
  onUpdateOutputMeta,
  onReuseParams,
  onCopyText,
}: LightboxProps) {
  const { messages } = useI18n();
  const lastItemRef = useRef<OutputItem | null>(current);
  if (current) lastItemRef.current = current;
  const activeItem = current ?? lastItemRef.current;

  const isOpen = open && Boolean(activeItem);
  const { mounted, state, finishExit } = useAnimatedPresence(isOpen, CLOSE_FALLBACK_MS);

  const onMountedChangeRef = useRef(onMountedChange);
  onMountedChangeRef.current = onMountedChange;
  useLayoutEffect(() => {
    onMountedChangeRef.current?.(mounted);
  }, [mounted]);

  const [infoOpen, setInfoOpen] = useState(true);
  const [animateSwitch, setAnimateSwitch] = useState(false);
  const suppressBackdropClickRef = useRef(false);

  const zoom = useLightboxZoom({
    mounted,
    isOpen,
    activeItem,
    getAnchorRect,
    finishExit,
  });

  useEffect(() => {
    if (isOpen) setAnimateSwitch(false);
  }, [isOpen]);

  const groups = useMemo(() => groupOutputsIntoBatches(items), [items]);
  const navItems = useMemo(() => flattenBatchNavOrder(groups), [groups]);

  const activeFilename = activeItem?.filename ?? "";
  const currentIdx = navItems.findIndex((it) => it.filename === activeFilename);
  const hasPrev = currentIdx > 0;
  const hasNext = currentIdx >= 0 && currentIdx < navItems.length - 1;
  const currentGroup = useMemo(
    () => findGroupForFilename(groups, activeFilename),
    [groups, activeFilename],
  );
  const inBatchIdx =
    currentGroup?.isBatch
      ? currentGroup.items.findIndex((it) => it.filename === activeFilename)
      : -1;

  const navigateTo = (item: OutputItem) => {
    zoom.resetInstant();
    setAnimateSwitch(true);
    onSelect(item);
  };

  const isVideo = activeItem ? isVideoOutput(activeItem) : false;

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft" && hasPrev) navigateTo(navItems[currentIdx - 1]);
      else if (e.key === "ArrowRight" && hasNext) navigateTo(navItems[currentIdx + 1]);
      else if (!isVideo && (e.key === "+" || e.key === "=")) {
        e.preventDefault();
        zoom.zoomBy(1.25);
      } else if (!isVideo && (e.key === "-" || e.key === "_")) {
        e.preventDefault();
        zoom.zoomBy(0.8);
      } else if (!isVideo && e.key === "0") {
        e.preventDefault();
        zoom.resetToFit();
      } else if (!isVideo && e.key === "1") {
        e.preventDefault();
        zoom.setNativeOneToOne();
      } else if (e.key === "i" || e.key === "I") {
        e.preventDefault();
        setInfoOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  if (!mounted || !activeItem) return null;

  const imgUrl = resolveApiUrl(baseUrl, activeItem.url);

  return createPortal(
    <div
      className={styles.overlay}
      data-theme="dark"
      data-state={state}
      role="dialog"
      aria-modal="true"
      aria-label={messages.lightbox.ariaLabel}
    >
      <div className={styles.backdrop} data-state={state} aria-hidden="true" />

      <LightboxToolbar
        state={state}
        item={activeItem}
        isVideo={isVideo}
        fitMode={zoom.fitMode}
        scale={zoom.scale}
        infoOpen={infoOpen}
        onZoomIn={() => zoom.zoomBy(1.25)}
        onZoomOut={() => zoom.zoomBy(0.8)}
        onResetFit={() => zoom.resetToFit()}
        onOneToOne={zoom.setNativeOneToOne}
        onToggleInfo={() => setInfoOpen((v) => !v)}
        onCopy={() => onCopy(activeItem)}
        onSaveAs={() => onSaveAs(activeItem)}
        onDelete={() => onDelete(activeItem)}
        onClose={onClose}
      />

      <div className={`${styles.body} ${zoom.flipping || !isOpen ? styles.bodyFlipping : ""}`}>
        <div
          ref={zoom.viewportRef}
          className={[
            styles.viewport,
            zoom.fitMode ? styles.fit : styles.zoomed,
            zoom.dragging ? styles.dragging : "",
            zoom.flipping || !isOpen ? styles.viewportFlipping : "",
          ]
            .filter(Boolean)
            .join(" ")}
          onWheel={(e) => {
            if (!isOpen || isVideo) return;
            e.preventDefault();
            zoom.zoomBy(e.deltaY < 0 ? 1.15 : 1 / 1.15);
          }}
          onPointerDown={(e) => {
            suppressBackdropClickRef.current =
              e.target === zoom.imgRef.current ||
              (e.target instanceof HTMLElement && Boolean(e.target.closest("video")));
            if (!isVideo) zoom.handlePointerDown(e);
          }}
          onPointerMove={zoom.handlePointerMove}
          onPointerUp={zoom.stopDragging}
          onPointerCancel={zoom.stopDragging}
          onClick={(e) => {
            if (!isOpen) return;
            const suppressed = suppressBackdropClickRef.current;
            suppressBackdropClickRef.current = false;
            if (suppressed) return;
            if (e.target === zoom.imgRef.current) return;
            if ((e.target as HTMLElement | null)?.closest("button, video")) return;
            onClose();
          }}
        >
          <div ref={zoom.stageRef} className={styles.stage}>
            {isVideo ? (
              <video
                ref={zoom.imgRef as React.RefObject<HTMLVideoElement>}
                key={activeItem.filename}
                src={imgUrl}
                poster={resolveApiUrl(baseUrl, videoPosterUrl(activeItem)!)}
                width={activeItem.width || undefined}
                height={activeItem.height || undefined}
                controls
                autoPlay
                loop
                playsInline
                className={[
                  styles.img,
                  styles.video,
                  animateSwitch && zoom.fitMode && isOpen ? styles.imgSwitch : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                onPointerDown={(e) => e.stopPropagation()}
                onClick={(e) => e.stopPropagation()}
              />
            ) : (
              <img
                ref={zoom.imgRef as React.RefObject<HTMLImageElement>}
                key={activeItem.filename}
                src={imgUrl}
                alt={activeItem.filename}
                width={activeItem.width || undefined}
                height={activeItem.height || undefined}
                draggable={false}
                onDoubleClick={(e) => {
                  e.stopPropagation();
                  if (!isOpen) return;
                  if (zoom.fitMode) zoom.setNativeOneToOne();
                  else zoom.resetToFit();
                }}
                className={[
                  styles.img,
                  animateSwitch && zoom.fitMode && isOpen ? styles.imgSwitch : "",
                ]
                  .filter(Boolean)
                  .join(" ")}
                style={
                  zoom.fitMode
                    ? undefined
                    : {
                        transform: `translate3d(${zoom.offset.x}px, ${zoom.offset.y}px, 0) scale(${zoom.scale})`,
                      }
                }
              />
            )}
          </div>

          {hasPrev && isOpen && (
            <Tooltip content={messages.lightbox.prevImage}>
              <button
                type="button"
                className={`${styles.navBtn} ${styles.navPrev}`}
                onPointerDown={(e) => e.stopPropagation()}
                onDoubleClick={(e) => e.stopPropagation()}
                onClick={(e) => {
                  e.stopPropagation();
                  navigateTo(navItems[currentIdx - 1]);
                }}
                aria-label={messages.lightbox.prevImage}
              >
                <IconChevronLeft size={18} />
              </button>
            </Tooltip>
          )}
          {hasNext && isOpen && (
            <Tooltip content={messages.lightbox.nextImage}>
              <button
                type="button"
                className={`${styles.navBtn} ${styles.navNext}`}
                onPointerDown={(e) => e.stopPropagation()}
                onDoubleClick={(e) => e.stopPropagation()}
                onClick={(e) => {
                  e.stopPropagation();
                  navigateTo(navItems[currentIdx + 1]);
                }}
                aria-label={messages.lightbox.nextImage}
              >
                <IconChevronRight size={18} />
              </button>
            </Tooltip>
          )}
        </div>

        <LightboxInspector
          open={infoOpen}
          isLightboxOpen={isOpen}
          item={activeItem}
          client={client}
          canTranslate={canTranslate}
          onToast={onToast}
          onUpdateOutputMeta={onUpdateOutputMeta}
          onReuseParams={onReuseParams}
          onCopyText={onCopyText}
          onClose={onClose}
        />
      </div>

      <div className={styles.footer} data-state={state}>
        <span>{messages.lightbox.shortcutsHint}</span>
        <span className={styles.counter}>
          {currentIdx >= 0
            ? (() => {
                const sb = activeItem.meta?.storyboard;
                if (sb?.role === "final") {
                  return `${messages.stage.storyboardFinalBadge} · ${currentIdx + 1} / ${navItems.length}`;
                }
                if (sb?.role === "shot" && sb.shot_index) {
                  return `S${sb.shot_index}${sb.shot_count ? `/${sb.shot_count}` : ""} · ${currentIdx + 1} / ${navItems.length}`;
                }
                return currentGroup?.isBatch && inBatchIdx >= 0
                  ? `Batch ${inBatchIdx + 1}/${currentGroup.items.length} · ${currentIdx + 1} / ${navItems.length}`
                  : `${currentIdx + 1} / ${navItems.length}`;
              })()
            : ""}
        </span>
      </div>
    </div>,
    document.body,
  );
}
