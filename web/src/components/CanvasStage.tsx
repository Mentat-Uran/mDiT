import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MutableRefObject,
  type RefObject,
} from "react";
import {
  findGroupForFilename,
  groupOutputsIntoBatches,
  type OutputGroup,
} from "../batchGroups";
import type { MditClient, OutputItem, OutputMetaPatch } from "../client";
import { isVideoOutput, resolveApiUrl, videoPosterUrl } from "../client";
import { itemFavorite, itemRating } from "../galleryView";
import type { PushToast } from "../hooks/useToasts";
import { useI18n } from "../i18n";
import { buildExportableRequestJson, extractPromptText } from "../outputMeta";
import {
  Button,
  DropdownMenu,
  IconChevronDown,
  IconChevronUp,
  IconCopy,
  IconDownload,
  IconImage,
  IconMaximize,
  IconMore,
  IconReuse,
  IconSpark,
  IconTrash,
  Popover,
  ScrollArea,
  Tooltip,
  useAnimatedPresence,
  type MenuEntry,
} from "../ui";
import { GalleryGrid } from "./GalleryGrid";
import { GalleryStrip } from "./GalleryStrip";
import { FavoriteButton, StarRating } from "./ImageRatingBar";
import type { FlipRect } from "./lightbox/flip";
import { ImageInspectorContent } from "./lightbox/LightboxInspector";
import styles from "./CanvasStage.module.scss";

export interface CanvasStageProps {
  baseUrl: string;
  items: OutputItem[];
  selected: OutputItem | null;
  client?: MditClient;
  canTranslate?: boolean;
  onToast?: PushToast;
  isGenerating: boolean;
  hideImage?: boolean;
  galleryExpanded?: boolean;
  imageRef?: RefObject<HTMLImageElement | HTMLVideoElement | null>;
  galleryAnchorGetterRef?: MutableRefObject<((filename: string) => FlipRect | null) | null>;
  onSetGalleryExpanded?: (open: boolean) => void;
  onSelect: (item: OutputItem) => void;
  onRefresh: () => void;
  onZoom: () => void;
  onZoomItem?: (item: OutputItem) => void;
  onCopy: (item: OutputItem) => void;
  onSaveAs: (item: OutputItem) => void;
  onDelete: (item: OutputItem) => Promise<void>;
  onDeleteBatch?: (items: OutputItem[]) => Promise<void>;
  onUpdateOutputMeta?: (filename: string, patch: OutputMetaPatch) => Promise<void>;
  onUpdateOutputsMetaBatch?: (filenames: string[], patch: OutputMetaPatch) => Promise<void>;
  onReuseParams: (item: OutputItem) => void;
  onCopyText: (label: string, text: string) => void;
}

interface BatchRailProps {
  baseUrl: string;
  group: OutputGroup;
  selectedFilename: string;
  hidden?: boolean;
  onSelect: (item: OutputItem) => void;
  onPrev: () => void;
  onNext: () => void;
}

function BatchRail({
  baseUrl,
  group,
  selectedFilename,
  hidden = false,
  onSelect,
  onPrev,
  onNext,
}: BatchRailProps) {
  const { messages } = useI18n();
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const activeBtnRef = useRef<HTMLButtonElement | null>(null);
  const [fadeEdges, setFadeEdges] = useState<{ top: boolean; bottom: boolean }>({
    top: false,
    bottom: false,
  });
  const currentIdx = Math.max(
    0,
    group.items.findIndex((it) => it.filename === selectedFilename),
  );
  const hasPrev = currentIdx > 0;
  const hasNext = currentIdx < group.items.length - 1;

  const syncFadeEdges = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const top = el.scrollTop > 2;
    const bottom = el.scrollTop + el.clientHeight < el.scrollHeight - 2;
    setFadeEdges((prev) =>
      prev.top === top && prev.bottom === bottom ? prev : { top, bottom },
    );
  }, []);

  useEffect(() => {
    activeBtnRef.current?.scrollIntoView?.({ block: "nearest" });
    syncFadeEdges();
  }, [selectedFilename, group.items.length, syncFadeEdges]);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    syncFadeEdges();
    el.addEventListener("scroll", syncFadeEdges, { passive: true });
    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(syncFadeEdges);
      ro.observe(el);
    }
    return () => {
      el.removeEventListener("scroll", syncFadeEdges);
      ro?.disconnect();
    };
  }, [syncFadeEdges]);

  const fadeClass =
    fadeEdges.top && fadeEdges.bottom
      ? styles.batchRailFadeBoth
      : fadeEdges.top
        ? styles.batchRailFadeTop
        : fadeEdges.bottom
          ? styles.batchRailFadeBottom
          : "";

  return (
    <aside
      className={`${styles.batchRail} ${hidden ? styles.batchRailHidden : ""}`}
      aria-label={messages.stage.batchPreviewTitle}
      aria-hidden={hidden || undefined}
      data-hidden={hidden ? "true" : "false"}
      data-testid="batch-rail"
    >
      <Button
        variant="ghost"
        size="xs"
        iconOnly
        disabled={!hasPrev}
        onClick={onPrev}
        title={messages.stage.prevInBatch}
        aria-label={messages.stage.prevInBatch}
        className={styles.batchNavBtn}
      >
        <IconChevronUp size={14} />
      </Button>

      <div
        ref={scrollRef}
        className={`${styles.batchRailScroll} ${fadeClass}`}
      >
        <div className={styles.batchRailList}>
          {group.items.map((item, idx) => {
            const active = item.filename === selectedFilename;
            const thumbSrc = resolveApiUrl(baseUrl, item.thumb_url ?? item.url);
            const sb = item.meta?.storyboard;
            const badgeText =
              sb?.role === "final"
                ? messages.stage.storyboardFinalBadge
                : sb?.role === "shot" && sb.shot_index
                  ? `S${sb.shot_index}`
                  : String(idx + 1);
            const tipPrefix =
              sb?.role === "final"
                ? messages.stage.storyboardFinalBadge
                : sb?.role === "shot" && sb.shot_index
                  ? `Shot #${sb.shot_index}`
                  : `#${idx + 1}`;
            return (
              <Tooltip
                key={item.filename}
                content={`${tipPrefix} · ${item.filename}${
                  item.meta?.params?.seed !== undefined
                    ? ` · seed ${String(item.meta.params.seed)}`
                    : ""
                }`}
              >
                <button
                  ref={active ? activeBtnRef : undefined}
                  type="button"
                  draggable={false}
                  className={`${styles.batchItem} ${active ? styles.batchItemActive : ""}`}
                  onClick={() => onSelect(item)}
                  onDragStart={(e) => e.preventDefault()}
                  aria-current={active ? "true" : undefined}
                >
                  <img
                    src={thumbSrc}
                    alt={item.filename}
                    width={64}
                    height={64}
                    draggable={false}
                    decoding="async"
                  />
                  <span className={styles.batchItemIdx}>{badgeText}</span>
                </button>
              </Tooltip>
            );
          })}
        </div>
      </div>

      <Button
        variant="ghost"
        size="xs"
        iconOnly
        disabled={!hasNext}
        onClick={onNext}
        title={messages.stage.nextInBatch}
        aria-label={messages.stage.nextInBatch}
        className={styles.batchNavBtn}
      >
        <IconChevronDown size={14} />
      </Button>
    </aside>
  );
}

export function CanvasStage({
  baseUrl,
  items,
  selected,
  client,
  canTranslate = false,
  onToast,
  isGenerating,
  hideImage = false,
  galleryExpanded = false,
  imageRef,
  galleryAnchorGetterRef,
  onSetGalleryExpanded,
  onSelect,
  onRefresh,
  onZoom,
  onZoomItem,
  onCopy,
  onSaveAs,
  onDelete,
  onDeleteBatch,
  onUpdateOutputMeta,
  onUpdateOutputsMetaBatch,
  onReuseParams,
  onCopyText,
}: CanvasStageProps) {
  const { messages, fmt } = useI18n();
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [confirmDeleteBatch, setConfirmDeleteBatch] = useState(false);
  const [infoPopoverOpen, setInfoPopoverOpen] = useState(false);
  const previewVideoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    if (hideImage) {
      previewVideoRef.current?.pause();
    }
  }, [hideImage]);
  const galleryPresence = useAnimatedPresence(galleryExpanded, 240);

  useEffect(() => {
    if (galleryExpanded || hideImage || !selected) {
      setInfoPopoverOpen(false);
    }
  }, [galleryExpanded, hideImage, selected]);

  const groups = useMemo(() => groupOutputsIntoBatches(items), [items]);
  const selectedGroup = useMemo(
    () => findGroupForFilename(groups, selected?.filename),
    [groups, selected?.filename],
  );
  const isViewingBatch = Boolean(selectedGroup?.isBatch && selected);

  const handleGallerySelect = useCallback(
    (item: OutputItem) => {
      setConfirmDelete(false);
      setConfirmDeleteBatch(false);
      onSelect(item);
    },
    [onSelect],
  );

  const stepInBatch = useCallback(
    (delta: number) => {
      if (!selectedGroup?.isBatch || !selected) return;
      const idx = selectedGroup.items.findIndex((it) => it.filename === selected.filename);
      if (idx < 0) return;
      const next = selectedGroup.items[idx + delta];
      if (next) handleGallerySelect(next);
    },
    [handleGallerySelect, selected, selectedGroup],
  );

  // Up/Down keyboard shortcuts to step through images within the active batch.
  useEffect(() => {
    if (!isViewingBatch || hideImage || galleryExpanded) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
      if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
      const target = e.target;
      if (
        target instanceof HTMLElement &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable ||
          target.closest('[role="dialog"]'))
      ) {
        return;
      }
      e.preventDefault();
      stepInBatch(e.key === "ArrowUp" ? -1 : 1);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [hideImage, isViewingBatch, stepInBatch]);

  const selectedUrl = selected ? resolveApiUrl(baseUrl, selected.url) : null;
  const meta = selected?.meta;
  const metaParams = meta?.params;
  const metaPrompt = extractPromptText(meta);
  const canReuse = Boolean(metaParams && Object.keys(metaParams).length > 0);
  const requestJson = buildExportableRequestJson(meta);

  const overflowEntries: MenuEntry[] = selected
    ? [
        ...(metaPrompt
          ? [
              {
                kind: "item" as const,
                id: "copy-prompt",
                label: messages.stage.copyPrompt,
                icon: <IconCopy size={14} />,
                onSelect: () => onCopyText(messages.stage.promptLabel, metaPrompt),
              },
            ]
          : []),
        ...(requestJson
          ? [
              {
                kind: "item" as const,
                id: "copy-json",
                label: messages.stage.copyRequestJson,
                icon: <IconCopy size={14} />,
                onSelect: () => onCopyText("Request JSON", requestJson),
              },
            ]
          : []),
        ...(metaPrompt || requestJson ? [{ kind: "separator" as const }] : []),
        {
          kind: "item" as const,
          id: "delete",
          label: confirmDelete ? messages.common.confirmDelete : messages.common.delete,
          icon: <IconTrash size={14} />,
          danger: true,
          keepOpen: !confirmDelete,
          onSelect: () => {
            if (!confirmDelete) {
              setConfirmDelete(true);
              setConfirmDeleteBatch(false);
              return;
            }
            setConfirmDelete(false);
            void onDelete(selected);
          },
        },
        ...(selectedGroup?.isBatch && onDeleteBatch
          ? [
              {
                kind: "item" as const,
                id: "delete-batch",
                label: confirmDeleteBatch
                  ? fmt(messages.stage.confirmDeleteBatch, {
                      count: selectedGroup.items.length,
                    })
                  : fmt(messages.stage.deleteBatch, {
                      count: selectedGroup.items.length,
                    }),
                icon: <IconTrash size={14} />,
                danger: true,
                keepOpen: !confirmDeleteBatch,
                onSelect: () => {
                  if (!confirmDeleteBatch) {
                    setConfirmDeleteBatch(true);
                    setConfirmDelete(false);
                    return;
                  }
                  setConfirmDeleteBatch(false);
                  void onDeleteBatch(selectedGroup.items);
                },
              },
            ]
          : []),
      ]
    : [];

  const batchIndexLabel = useMemo(() => {
    if (!selectedGroup?.isBatch || !selected) return null;
    const sb = selected.meta?.storyboard;
    if (sb?.role === "final") {
      return `${messages.stage.storyboardFinalBadge}${
        sb.shot_count ? ` · ${sb.shot_count}S` : ""
      }`;
    }
    if (sb?.role === "shot" && sb.shot_index && sb.shot_count) {
      return `S${sb.shot_index}/${sb.shot_count}`;
    }
    const idx = selectedGroup.items.findIndex((it) => it.filename === selected.filename);
    return idx >= 0 ? `${idx + 1}/${selectedGroup.items.length}` : null;
  }, [messages.stage.storyboardFinalBadge, selected, selectedGroup]);

  const handleGridOpenLightbox = useCallback(
    (item: OutputItem) => {
      if (onZoomItem) {
        onZoomItem(item);
      } else {
        handleGallerySelect(item);
        onZoom();
      }
    },
    [handleGallerySelect, onZoom, onZoomItem],
  );

  const handleGridDeleteBatch = useCallback(
    async (batchItems: OutputItem[]) => {
      if (onDeleteBatch) {
        await onDeleteBatch(batchItems);
      } else {
        for (const it of batchItems) {
          await onDelete(it);
        }
      }
    },
    [onDelete, onDeleteBatch],
  );

  return (
    <section className={styles.stage}>
      {isGenerating && <div className={styles.generatingBar} aria-hidden="true" />}

      <div
        className={`${styles.viewport} ${galleryExpanded ? styles.viewportRecessed : ""}`}
        aria-hidden={galleryExpanded || undefined}
      >
        {selected && (
          <div className={styles.floatingTop}>
            <Popover
              open={infoPopoverOpen}
              onOpenChange={setInfoPopoverOpen}
              align="start"
              width={360}
              paddingless
              trigger={
                <Tooltip content={infoPopoverOpen ? undefined : messages.stage.toggleImageInfo}>
                  <button
                    type="button"
                    className={`${styles.infoPill} ${
                      infoPopoverOpen ? styles.infoPillOpen : ""
                    }`}
                    onClick={() => setInfoPopoverOpen((v) => !v)}
                    aria-expanded={infoPopoverOpen}
                    aria-label={messages.stage.toggleImageInfo}
                    data-testid="stage-info-pill"
                  >
                    <span className={styles.filename}>{selected.filename}</span>
                    {batchIndexLabel && (
                      <span className={styles.metaText}>{batchIndexLabel}</span>
                    )}
                    <IconChevronDown size={13} className={styles.infoChevron} />
                  </button>
                </Tooltip>
              }
            >
              <ScrollArea
                className={styles.infoPopoverScroll}
                contentClassName={styles.infoPopoverBody}
              >
                <div className={styles.infoPopoverFilename}>{selected.filename}</div>
                <ImageInspectorContent
                  active={infoPopoverOpen}
                  item={selected}
                  client={client}
                  canTranslate={canTranslate}
                  onToast={onToast}
                  onCopyText={onCopyText}
                />
              </ScrollArea>
            </Popover>

            <div className={styles.topRightPills}>
              {onUpdateOutputMeta && (
                <div className={styles.ratingPill}>
                  <FavoriteButton
                    active={itemFavorite(selected)}
                    size="sm"
                    onToggle={() =>
                      void onUpdateOutputMeta(selected.filename, {
                        favorite: !itemFavorite(selected),
                      })
                    }
                  />
                  <span className={styles.pillSep} aria-hidden="true" />
                  <StarRating
                    value={itemRating(selected)}
                    size="sm"
                    onChange={(next) =>
                      void onUpdateOutputMeta(selected.filename, { rating: next })
                    }
                  />
                </div>
              )}

              <div className={styles.actionPill}>
              <Button
                variant="ghost"
                size="xs"
                iconOnly
                onClick={onZoom}
                title={messages.stage.zoomPreview}
                aria-label={messages.stage.zoomPreview}
              >
                <IconMaximize size={14} />
              </Button>
              <Button
                variant="ghost"
                size="xs"
                iconOnly
                onClick={() => onCopy(selected)}
                title={messages.stage.copyImage}
                aria-label={messages.stage.copyImage}
              >
                <IconCopy size={14} />
              </Button>
              <Button
                variant="ghost"
                size="xs"
                iconOnly
                onClick={() => onSaveAs(selected)}
                title={messages.stage.saveAs}
                aria-label={messages.stage.saveAs}
              >
                <IconDownload size={14} />
              </Button>
              {canReuse && (
                <Button
                  variant="ghost"
                  size="xs"
                  iconOnly
                  onClick={() => onReuseParams(selected)}
                  title={messages.stage.reuseParams}
                  aria-label={messages.stage.reuseParams}
                >
                  <IconReuse size={14} />
                </Button>
              )}
              <DropdownMenu
                align="end"
                entries={overflowEntries}
                trigger={({ open, onClick }) => (
                  <Button
                    variant="ghost"
                    size="xs"
                    iconOnly
                    active={open}
                    onClick={() => {
                      setConfirmDelete(false);
                      setConfirmDeleteBatch(false);
                      onClick();
                    }}
                    title={messages.common.moreActions}
                    aria-label={messages.common.moreActions}
                  >
                    <IconMore size={14} />
                  </Button>
                )}
              />
            </div>
            </div>
          </div>
        )}

        {selected && selectedUrl ? (
          <div className={styles.frame}>
            {isVideoOutput(selected) ? (
              <video
                ref={(el) => {
                  previewVideoRef.current = el;
                  if (imageRef) {
                    (imageRef as MutableRefObject<HTMLImageElement | HTMLVideoElement | null>).current = el;
                  }
                }}
                key={selected.filename}
                src={selectedUrl}
                poster={resolveApiUrl(baseUrl, videoPosterUrl(selected)!)}
                width={selected.width || undefined}
                height={selected.height || undefined}
                controls
                loop
                playsInline
                preload="metadata"
                className={`${styles.image} ${styles.video} ${
                  hideImage ? styles.imageHidden : ""
                }`}
              />
            ) : (
              <img
                ref={(el) => {
                  if (imageRef) {
                    (imageRef as MutableRefObject<HTMLImageElement | HTMLVideoElement | null>).current = el;
                  }
                }}
                key={selected.filename}
                src={selectedUrl}
                alt={selected.filename}
                width={selected.width || undefined}
                height={selected.height || undefined}
                onClick={onZoom}
                className={`${styles.image} ${hideImage ? styles.imageHidden : ""}`}
                draggable={false}
              />
            )}
          </div>
        ) : (
          <div className={styles.emptyState}>
            <div
              className={`${styles.emptyIcon} ${isGenerating ? styles.generatingPulse : ""}`}
            >
              {isGenerating ? <IconSpark size={20} /> : <IconImage size={20} />}
            </div>
            <h2 className={styles.emptyTitle}>
              {isGenerating ? messages.stage.emptyGenerating : messages.stage.emptyTitle}
            </h2>
            <p className={styles.emptySub}>{messages.stage.emptySubtitle}</p>
          </div>
        )}

        {isViewingBatch && selectedGroup && selected && (
          <BatchRail
            baseUrl={baseUrl}
            group={selectedGroup}
            selectedFilename={selected.filename}
            hidden={hideImage}
            onSelect={handleGallerySelect}
            onPrev={() => stepInBatch(-1)}
            onNext={() => stepInBatch(1)}
          />
        )}
      </div>

      <GalleryStrip
        baseUrl={baseUrl}
        items={items}
        groups={groups}
        selected={selected}
        onSelect={handleGallerySelect}
        onRefresh={onRefresh}
        onExpandGallery={
          onSetGalleryExpanded ? () => onSetGalleryExpanded(true) : undefined
        }
      />

      {galleryPresence.mounted && (
        <div
          className={styles.galleryLayer}
          data-state={galleryPresence.state}
          data-testid="gallery-sheet"
          onAnimationEnd={(e) => {
            if (e.target === e.currentTarget && !galleryExpanded) {
              galleryPresence.finishExit();
            }
          }}
        >
          <GalleryGrid
            baseUrl={baseUrl}
            items={items}
            selected={selected}
            hiddenFilename={hideImage ? selected?.filename ?? null : null}
            anchorGetterRef={galleryAnchorGetterRef}
            onOpenLightbox={handleGridOpenLightbox}
            onClose={() => onSetGalleryExpanded?.(false)}
            onRefresh={onRefresh}
            onUpdateMeta={onUpdateOutputMeta ?? (async () => {})}
            onUpdateMetaBatch={onUpdateOutputsMetaBatch ?? (async () => {})}
            onDeleteBatch={handleGridDeleteBatch}
          />
        </div>
      )}
    </section>
  );
}
