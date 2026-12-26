import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { LoraEntry, OutputItem } from "../api";
import { resolveApiUrl } from "../api";
import { useI18n } from "../i18n";
import { formatBytes, formatDurationMs } from "../imageActions";
import {
  Badge,
  Button,
  DockPanel,
  IconChevronLeft,
  IconChevronRight,
  IconClose,
  IconCopy,
  IconDownload,
  IconInfo,
  IconReuse,
  IconTrash,
  IconZoomIn,
  IconZoomOut,
  ScrollArea,
  useAnimatedPresence,
} from "../ui";
import styles from "./Lightbox.module.scss";

export interface LightboxProps {
  open?: boolean;
  baseUrl: string;
  items: OutputItem[];
  current: OutputItem | null;
  getAnchorRect?: () => DOMRect | null;
  onMountedChange?: (mounted: boolean) => void;
  onSelect: (item: OutputItem) => void;
  onClose: () => void;
  onCopy: (item: OutputItem) => void;
  onSaveAs: (item: OutputItem) => void;
  onDelete: (item: OutputItem) => Promise<void>;
  onReuseParams: (item: OutputItem) => void;
  onCopyText: (label: string, text: string) => void;
}

const MIN_SCALE = 0.25;
const MAX_SCALE = 5.0;
const CLOSE_MS = 250;

function shortPathName(p: string): string {
  const parts = p.replace(/\\/g, "/").split("/");
  return parts[parts.length - 1] || p;
}

function formatParamValue(v: unknown): string {
  if (v === null || v === undefined) return "null";
  if (typeof v === "boolean") return v ? "true" : "false";
  if (typeof v === "number") return String(v);
  if (typeof v === "string") return v;
  return JSON.stringify(v);
}

function formatTimestamp(ms: number | undefined): string {
  if (!ms) return "-";
  const d = new Date(ms);
  return Number.isNaN(d.getTime()) ? "-" : d.toLocaleString();
}

export function Lightbox({
  open = true,
  baseUrl,
  items,
  current,
  getAnchorRect,
  onMountedChange,
  onSelect,
  onClose,
  onCopy,
  onSaveAs,
  onDelete,
  onReuseParams,
  onCopyText,
}: LightboxProps) {
  const { messages, timingLabel, residencyLabel } = useI18n();
  const lastItemRef = useRef<OutputItem | null>(current);
  if (current) lastItemRef.current = current;
  const activeItem = current ?? lastItemRef.current;

  const isOpen = open && Boolean(activeItem);
  const { mounted, state } = useAnimatedPresence(isOpen, CLOSE_MS);

  const onMountedChangeRef = useRef(onMountedChange);
  onMountedChangeRef.current = onMountedChange;
  useLayoutEffect(() => {
    onMountedChangeRef.current?.(mounted);
  }, [mounted]);

  const [scale, setScale] = useState(1);
  const [fitMode, setFitMode] = useState(true);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [infoOpen, setInfoOpen] = useState(true);
  const [animateSwitch, setAnimateSwitch] = useState(false);
  const [flipping, setFlipping] = useState(false);

  const dragStart = useRef({ x: 0, y: 0, ox: 0, oy: 0 });
  const viewportRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);
  const getAnchorRectRef = useRef(getAnchorRect);
  getAnchorRectRef.current = getAnchorRect;

  const activeFilename = activeItem?.filename ?? "";
  const currentIdx = items.findIndex((it) => it.filename === activeFilename);
  const hasPrev = currentIdx > 0;
  const hasNext = currentIdx >= 0 && currentIdx < items.length - 1;

  const navigateTo = (item: OutputItem) => {
    setAnimateSwitch(true);
    onSelect(item);
  };

  const resetToFit = () => {
    setFitMode(true);
    setScale(1);
    setOffset({ x: 0, y: 0 });
  };

  const setNativeOneToOne = () => {
    setFitMode(false);
    setScale(1);
    setOffset({ x: 0, y: 0 });
  };

  const computeFitScale = () => {
    const vp = viewportRef.current;
    if (!vp || !activeItem?.width || !activeItem?.height) return 1;
    const sw = (vp.clientWidth - 64) / activeItem.width;
    const sh = (vp.clientHeight - 48) / activeItem.height;
    return Math.min(1, sw, sh);
  };

  const zoomBy = (factor: number) => {
    setFitMode(false);
    setScale((prev) => {
      const base = fitMode ? computeFitScale() : prev;
      return Math.max(MIN_SCALE, Math.min(MAX_SCALE, Number((base * factor).toFixed(3))));
    });
  };

  useEffect(() => {
    resetToFit();
    setConfirmDelete(false);
  }, [activeFilename]);

  // Shared-element FLIP zoom animation on open and reverse zoom on close
  useLayoutEffect(() => {
    if (!mounted || !activeItem) return;
    const img = imgRef.current;
    const vp = viewportRef.current;
    if (!img || !vp) return;

    const computeFlipTransform = (anchor: DOMRect): string | null => {
      const vpRect = vp.getBoundingClientRect();
      if (vpRect.width <= 0 || vpRect.height <= 0 || anchor.width <= 0 || anchor.height <= 0) {
        return null;
      }

      // Use un-transformed layout dimensions (works identically in Fit and Zoomed modes)
      let layoutW = img.offsetWidth;
      let layoutH = img.offsetHeight;
      if (layoutW <= 0 || layoutH <= 0) {
        const natW = activeItem.width || img.naturalWidth || anchor.width;
        const natH = activeItem.height || img.naturalHeight || anchor.height;
        if (natW > 0 && natH > 0) {
          const maxW = Math.max(1, vpRect.width - 64);
          const maxH = Math.max(1, vpRect.height - 48);
          const k = Math.min(1, maxW / natW, maxH / natH);
          layoutW = natW * k;
          layoutH = natH * k;
        }
      }
      if (layoutW <= 0 || layoutH <= 0) return null;

      const destCx = vpRect.left + vpRect.width / 2;
      const destCy = vpRect.top + vpRect.height / 2;
      const srcCx = anchor.left + anchor.width / 2;
      const srcCy = anchor.top + anchor.height / 2;
      const dx = srcCx - destCx;
      const dy = srcCy - destCy;
      const s = Math.max(
        0.05,
        Math.min(4, Math.min(anchor.width / layoutW, anchor.height / layoutH)),
      );
      return `translate3d(${dx.toFixed(1)}px, ${dy.toFixed(1)}px, 0) scale(${s.toFixed(4)})`;
    };

    const anchor = getAnchorRectRef.current?.() ?? null;
    const flipTransform = anchor ? computeFlipTransform(anchor) : null;

    if (isOpen) {
      setAnimateSwitch(false);
      setFlipping(true);
      img.style.transition = "none";
      img.style.transform = flipTransform ?? "scale(0.9)";
      img.style.opacity = flipTransform ? "1" : "0";
      void img.offsetWidth;

      img.style.transition =
        "transform 280ms cubic-bezier(0.16, 1, 0.3, 1), opacity 220ms cubic-bezier(0.16, 1, 0.3, 1)";
      img.style.transform = "translate3d(0, 0, 0) scale(1)";
      img.style.opacity = "1";

      const timer = window.setTimeout(() => {
        if (imgRef.current) {
          imgRef.current.style.transition = "";
          imgRef.current.style.transform = "";
          imgRef.current.style.opacity = "";
        }
        setFlipping(false);
      }, 290);
      return () => window.clearTimeout(timer);
    }

    // Closing: keep viewport layout fixed (DockPanel width unchanged) and reverse FLIP
    // cleanly from current Fit or Zoomed transform straight onto the canvas image rect.
    setAnimateSwitch(false);
    img.style.transition = "none";
    img.style.transform = fitMode
      ? "translate3d(0, 0, 0) scale(1)"
      : `translate(${offset.x}px, ${offset.y}px) scale(${scale})`;
    img.style.opacity = "1";
    void img.offsetWidth;

    img.style.transition =
      "transform 240ms cubic-bezier(0.16, 1, 0.3, 1), opacity 220ms cubic-bezier(0.16, 1, 0.3, 1)";
    img.style.transform = flipTransform ?? "scale(0.9)";
    img.style.opacity = flipTransform ? "1" : "0";
  }, [mounted, isOpen]);

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowLeft" && hasPrev) navigateTo(items[currentIdx - 1]);
      else if (e.key === "ArrowRight" && hasNext) navigateTo(items[currentIdx + 1]);
      else if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        zoomBy(1.25);
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        zoomBy(0.8);
      } else if (e.key === "0") {
        e.preventDefault();
        resetToFit();
      } else if (e.key === "1") {
        e.preventDefault();
        setNativeOneToOne();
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
  const displayZoomPct = fitMode ? messages.lightbox.fit : `${Math.round(scale * 100)}%`;

  const meta = activeItem.meta;
  const metaParams = meta?.params ?? null;
  const promptText =
    (typeof metaParams?.prompt === "string" ? metaParams.prompt : undefined) ??
    meta?.prompt ??
    "";
  const negPromptText =
    typeof metaParams?.negative_prompt === "string" ? metaParams.negative_prompt : "";

  const scalarParams = metaParams
    ? Object.entries(metaParams).filter(
        ([k]) => k !== "prompt" && k !== "negative_prompt",
      )
    : [];
  const modelEntries = meta?.models ? Object.entries(meta.models) : [];
  const timingEntries = meta?.timings
    ? Object.entries(meta.timings).filter(([, v]) => typeof v === "number" && v > 0.01)
    : [];

  const canReuse = Boolean(metaParams && Object.keys(metaParams).length > 0);
  const exportableRequestJson =
    meta && meta.recipe
      ? JSON.stringify(
          {
            recipe: meta.recipe,
            residency: meta.residency,
            models: meta.models,
            params: meta.params,
          },
          null,
          2,
        )
      : null;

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
      <div className={styles.topbar} data-state={state}>
        <div className={styles.titleGroup}>
          <strong>{activeItem.filename}</strong>
          <span>
            {activeItem.width && activeItem.height
              ? `${activeItem.width}×${activeItem.height}`
              : ""}
            {" · "}
            {formatBytes(activeItem.size_bytes)}
            {meta?.timings?.total_ms !== undefined &&
              ` · ${formatDurationMs(meta.timings.total_ms)}`}
          </span>
        </div>

        <div className={styles.controls}>
          <div className={styles.zoomPill}>
            <Button
              variant="ghost"
              size="xs"
              iconOnly
              onClick={() => zoomBy(0.8)}
              title={messages.lightbox.zoomOut}
              aria-label={messages.lightbox.zoomOut}
            >
              <IconZoomOut size={14} />
            </Button>
            <span className={styles.zoomVal}>{displayZoomPct}</span>
            <Button
              variant="ghost"
              size="xs"
              iconOnly
              onClick={() => zoomBy(1.25)}
              title={messages.lightbox.zoomIn}
              aria-label={messages.lightbox.zoomIn}
            >
              <IconZoomIn size={14} />
            </Button>
            <Button
              variant={fitMode ? "primary" : "ghost"}
              size="xs"
              onClick={resetToFit}
            >
              {messages.lightbox.fit}
            </Button>
            <Button
              variant={!fitMode && Math.abs(scale - 1) < 0.01 ? "primary" : "ghost"}
              size="xs"
              onClick={setNativeOneToOne}
            >
              1:1
            </Button>
          </div>

          <div className={styles.sep} />

          <Button
            variant={infoOpen ? "accent" : "ghost"}
            size="xs"
            onClick={() => setInfoOpen((v) => !v)}
          >
            <IconInfo size={14} />
            <span>{messages.lightbox.inspector}</span>
          </Button>

          <Button variant="ghost" size="xs" onClick={() => onCopy(activeItem)}>
            <IconCopy size={14} />
            <span>{messages.common.copy}</span>
          </Button>
          <Button variant="ghost" size="xs" onClick={() => onSaveAs(activeItem)}>
            <IconDownload size={14} />
            <span>{messages.common.save}</span>
          </Button>
          <Button
            variant={confirmDelete ? "danger" : "ghostDanger"}
            size="xs"
            onClick={() => {
              if (!confirmDelete) {
                setConfirmDelete(true);
                return;
              }
              void onDelete(activeItem);
              setConfirmDelete(false);
            }}
            onMouseLeave={() => setConfirmDelete(false)}
          >
            <IconTrash size={14} />
            <span>
              {confirmDelete ? messages.common.confirmDelete : messages.common.delete}
            </span>
          </Button>

          <Button
            variant="ghost"
            size="xs"
            iconOnly
            onClick={onClose}
            title={messages.common.close}
            aria-label={messages.common.close}
          >
            <IconClose size={15} />
          </Button>
        </div>
      </div>

      <div className={`${styles.body} ${flipping || !isOpen ? styles.bodyFlipping : ""}`}>
        <div
          ref={viewportRef}
          className={[
            styles.viewport,
            fitMode ? styles.fit : styles.zoomed,
            dragging ? styles.dragging : "",
            flipping || !isOpen ? styles.viewportFlipping : "",
          ]
            .filter(Boolean)
            .join(" ")}
          onWheel={(e) => {
            if (!isOpen) return;
            e.preventDefault();
            zoomBy(e.deltaY < 0 ? 1.15 : 1 / 1.15);
          }}
          onPointerDown={(e) => {
            if (!isOpen || e.button !== 0 || fitMode) return;
            setDragging(true);
            dragStart.current = { x: e.clientX, y: e.clientY, ox: offset.x, oy: offset.y };
            (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
          }}
          onPointerMove={(e) => {
            if (!dragging) return;
            setOffset({
              x: dragStart.current.ox + (e.clientX - dragStart.current.x),
              y: dragStart.current.oy + (e.clientY - dragStart.current.y),
            });
          }}
          onPointerUp={() => setDragging(false)}
          onDoubleClick={() => (fitMode ? setNativeOneToOne() : resetToFit())}
        >
          <img
            ref={imgRef}
            key={activeItem.filename}
            src={imgUrl}
            alt={activeItem.filename}
            draggable={false}
            className={[
              styles.img,
              animateSwitch && fitMode && isOpen ? styles.imgSwitch : "",
            ]
              .filter(Boolean)
              .join(" ")}
            style={
              fitMode || !isOpen
                ? undefined
                : { transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})` }
            }
          />

          {hasPrev && isOpen && (
            <button
              type="button"
              className={`${styles.navBtn} ${styles.navPrev}`}
              onClick={(e) => {
                e.stopPropagation();
                navigateTo(items[currentIdx - 1]);
              }}
              title={messages.lightbox.prevImage}
              aria-label={messages.lightbox.prevImage}
            >
              <IconChevronLeft size={18} />
            </button>
          )}
          {hasNext && isOpen && (
            <button
              type="button"
              className={`${styles.navBtn} ${styles.navNext}`}
              onClick={(e) => {
                e.stopPropagation();
                navigateTo(items[currentIdx + 1]);
              }}
              title={messages.lightbox.nextImage}
              aria-label={messages.lightbox.nextImage}
            >
              <IconChevronRight size={18} />
            </button>
          )}
        </div>

        <DockPanel
          side="right"
          open={infoOpen}
          width={340}
          disableTransition={!isOpen}
          ariaLabel={messages.lightbox.inspector}
          className={!isOpen ? styles.sideClosing : ""}
          innerClassName={styles.side}
        >
          <ScrollArea
            className={styles.sideScroll}
            contentClassName={styles.sideScrollContent}
          >
            <div className={styles.section}>
              <div className={styles.sectionHead}>
                <span>{messages.lightbox.fileAndRecipe}</span>
                {meta?.recipe && (
                  <Badge tone="accent" mono>
                    {meta.recipe}
                  </Badge>
                )}
              </div>
              <div className={styles.kvGrid}>
                <div className={styles.kv}>
                  <span>{messages.lightbox.resolution}</span>
                  <code>
                    {activeItem.width && activeItem.height
                      ? `${activeItem.width} × ${activeItem.height}`
                      : "-"}
                  </code>
                </div>
                <div className={styles.kv}>
                  <span>{messages.lightbox.sizeFormat}</span>
                  <code>
                    {formatBytes(activeItem.size_bytes)} ·{" "}
                    {activeItem.mime_type.replace("image/", "").toUpperCase()}
                  </code>
                </div>
                {meta?.residency && (
                  <div className={styles.kv}>
                    <span>{messages.lightbox.residency}</span>
                    <code>{residencyLabel(meta.residency)}</code>
                  </div>
                )}
                <div className={styles.kv}>
                  <span>{messages.lightbox.createdAt}</span>
                  <code>
                    {formatTimestamp(meta?.created_at_ms ?? activeItem.modified_ms)}
                  </code>
                </div>
              </div>
            </div>

            {!meta ? (
              <div className={styles.emptyMeta}>{messages.lightbox.noMeta}</div>
            ) : (
              <>
                {promptText && (
                  <div className={styles.section}>
                    <div className={styles.sectionHead}>
                      <span>{messages.lightbox.prompt}</span>
                      <Button
                        variant="ghost"
                        size="xs"
                        onClick={() => onCopyText(messages.lightbox.prompt, promptText)}
                      >
                        {messages.common.copy}
                      </Button>
                    </div>
                    <div className={styles.promptBox}>{promptText}</div>
                  </div>
                )}

                {negPromptText && (
                  <div className={styles.section}>
                    <div className={styles.sectionHead}>
                      <span>{messages.lightbox.negativePrompt}</span>
                      <Button
                        variant="ghost"
                        size="xs"
                        onClick={() =>
                          onCopyText(messages.lightbox.negativePrompt, negPromptText)
                        }
                      >
                        {messages.common.copy}
                      </Button>
                    </div>
                    <div className={`${styles.promptBox} ${styles.promptNeg}`}>
                      {negPromptText}
                    </div>
                  </div>
                )}

                {scalarParams.length > 0 && (
                  <div className={styles.section}>
                    <div className={styles.sectionHead}>
                      <span>
                        {messages.lightbox.parameters} ({scalarParams.length})
                      </span>
                    </div>
                    <div className={styles.kvGrid}>
                      {scalarParams.map(([k, v]) => (
                        <div key={k} className={styles.kv}>
                          <span>{messages.fields[k]?.label ?? k}</span>
                          <code title={formatParamValue(v)}>{formatParamValue(v)}</code>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {modelEntries.length > 0 && (
                  <div className={styles.section}>
                    <div className={styles.sectionHead}>
                      <span>{messages.lightbox.models}</span>
                    </div>
                    <div className={styles.kvGrid}>
                      {modelEntries.map(([k, v]) => {
                        if (Array.isArray(v)) {
                          const loras = v as LoraEntry[];
                          return (
                            <div key={k} className={`${styles.section} ${styles.kvFull}`}>
                              <span className={styles.sectionHead}>
                                {messages.modelSlots[k] ?? k} ({loras.length})
                              </span>
                              {loras.length === 0 ? (
                                <div className={styles.kv}>
                                  <code>{messages.common.none}</code>
                                </div>
                              ) : (
                                loras.map((l, idx) => {
                                  const raw = l.path || l.name || "";
                                  return (
                                    <div key={idx} className={styles.loraRow}>
                                      <code title={raw}>{shortPathName(raw)}</code>
                                      <span>{Number(l.strength).toFixed(2)}</span>
                                    </div>
                                  );
                                })
                              )}
                            </div>
                          );
                        }
                        const raw = String(v ?? "");
                        return (
                          <div key={k} className={`${styles.kv} ${styles.kvFull}`}>
                            <span>{messages.modelSlots[k] ?? k}</span>
                            <code title={raw}>{shortPathName(raw) || "-"}</code>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {timingEntries.length > 0 && (
                  <div className={styles.section}>
                    <div className={styles.sectionHead}>
                      <span>{messages.lightbox.timings}</span>
                    </div>
                    <div className={styles.kvGrid}>
                      {timingEntries.map(([k, v]) => (
                        <div key={k} className={styles.kv}>
                          <span>{timingLabel(k)}</span>
                          <code>{formatDurationMs(v)}</code>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </ScrollArea>

          {(canReuse || exportableRequestJson) && (
            <div className={styles.sideFoot}>
              {canReuse && (
                <Button
                  variant="primary"
                  size="sm"
                  onClick={() => {
                    onReuseParams(activeItem);
                    onClose();
                  }}
                >
                  <IconReuse size={14} />
                  <span>{messages.stage.reuseParams}</span>
                </Button>
              )}
              {exportableRequestJson && (
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => onCopyText("Request JSON", exportableRequestJson)}
                >
                  <IconCopy size={14} />
                  <span>{messages.stage.copyRequestJson}</span>
                </Button>
              )}
            </div>
          )}
        </DockPanel>
      </div>

      <div className={styles.footer} data-state={state}>
        <span>{messages.lightbox.shortcutsHint}</span>
        <span className={styles.counter}>
          {currentIdx >= 0 ? `${currentIdx + 1} / ${items.length}` : ""}
        </span>
      </div>
    </div>,
    document.body,
  );
}
