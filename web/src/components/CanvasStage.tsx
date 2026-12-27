import { useCallback, useEffect, useMemo, useRef, useState, type RefObject } from "react";
import {
  findGroupForFilename,
  groupOutputsIntoBatches,
  type OutputGroup,
} from "../batchGroups";
import type { OutputItem } from "../client";
import { resolveApiUrl } from "../client";
import { useI18n } from "../i18n";
import { formatDurationMs } from "../imageActions";
import { buildExportableRequestJson, extractPromptText } from "../outputMeta";
import {
  Button,
  DropdownMenu,
  IconChevronDown,
  IconChevronUp,
  IconCopy,
  IconDownload,
  IconImage,
  IconLayers,
  IconMaximize,
  IconMore,
  IconReuse,
  IconSpark,
  IconTrash,
  ScrollArea,
  Tooltip,
  type MenuEntry,
} from "../ui";
import { GalleryStrip } from "./GalleryStrip";
import styles from "./CanvasStage.module.scss";

export interface CanvasStageProps {
  baseUrl: string;
  items: OutputItem[];
  selected: OutputItem | null;
  isGenerating: boolean;
  hideImage?: boolean;
  imageRef?: RefObject<HTMLImageElement | null>;
  onSelect: (item: OutputItem) => void;
  onRefresh: () => void;
  onZoom: () => void;
  onCopy: (item: OutputItem) => void;
  onSaveAs: (item: OutputItem) => void;
  onDelete: (item: OutputItem) => Promise<void>;
  onDeleteBatch?: (items: OutputItem[]) => Promise<void>;
  onReuseParams: (item: OutputItem) => void;
  onCopyText: (label: string, text: string) => void;
}

interface BatchRailProps {
  baseUrl: string;
  group: OutputGroup;
  selectedFilename: string;
  onSelect: (item: OutputItem) => void;
  onPrev: () => void;
  onNext: () => void;
}

function BatchRail({
  baseUrl,
  group,
  selectedFilename,
  onSelect,
  onPrev,
  onNext,
}: BatchRailProps) {
  const { messages } = useI18n();
  const activeBtnRef = useRef<HTMLButtonElement | null>(null);
  const currentIdx = Math.max(
    0,
    group.items.findIndex((it) => it.filename === selectedFilename),
  );
  const hasPrev = currentIdx > 0;
  const hasNext = currentIdx < group.items.length - 1;

  useEffect(() => {
    activeBtnRef.current?.scrollIntoView?.({ block: "nearest" });
  }, [selectedFilename]);

  return (
    <aside
      className={styles.batchRail}
      aria-label={messages.stage.batchPreviewTitle}
      data-testid="batch-rail"
    >
      <div className={styles.batchRailHeader}>
        <span className={styles.batchRailTitle}>
          <IconLayers size={12} />
          <span>{`${currentIdx + 1}/${group.items.length}`}</span>
        </span>
      </div>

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

      <ScrollArea
        orientation="vertical"
        className={styles.batchRailScroll}
        contentClassName={styles.batchRailList}
      >
        {group.items.map((item, idx) => {
          const active = item.filename === selectedFilename;
          const thumbSrc = resolveApiUrl(baseUrl, item.thumb_url ?? item.url);
          return (
            <Tooltip
              key={item.filename}
              content={`#${idx + 1} · ${item.filename}${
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
                <span className={styles.batchItemIdx}>{idx + 1}</span>
              </button>
            </Tooltip>
          );
        })}
      </ScrollArea>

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
  isGenerating,
  hideImage = false,
  imageRef,
  onSelect,
  onRefresh,
  onZoom,
  onCopy,
  onSaveAs,
  onDelete,
  onDeleteBatch,
  onReuseParams,
  onCopyText,
}: CanvasStageProps) {
  const { messages, fmt } = useI18n();
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [confirmDeleteBatch, setConfirmDeleteBatch] = useState(false);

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
    if (!isViewingBatch || hideImage) return;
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

  const metaBits: string[] = [];
  if (selectedGroup?.isBatch && selected) {
    const idx = selectedGroup.items.findIndex((it) => it.filename === selected.filename);
    if (idx >= 0) {
      metaBits.push(`${idx + 1}/${selectedGroup.items.length}`);
    }
  }
  if (selected?.width && selected?.height) {
    metaBits.push(`${selected.width}×${selected.height}`);
  }
  if (meta?.timings?.total_ms !== undefined) {
    metaBits.push(formatDurationMs(meta.timings.total_ms));
  }

  return (
    <section className={styles.stage}>
      <div className={styles.stageBody}>
        <div className={styles.viewport}>
          {isGenerating && <div className={styles.generatingBar} aria-hidden="true" />}

          {selected && (
            <div className={styles.floatingTop}>
              <div className={styles.infoPill}>
                <Tooltip content={selected.filename}>
                  <span className={styles.filename}>{selected.filename}</span>
                </Tooltip>
                {metaBits.length > 0 && (
                  <span className={styles.metaText}>{metaBits.join(" · ")}</span>
                )}
              </div>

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
          )}

          {selected && selectedUrl ? (
            <div className={styles.frame}>
              <img
                ref={imageRef}
                key={selected.filename}
                src={selectedUrl}
                alt={selected.filename}
                width={selected.width || undefined}
                height={selected.height || undefined}
                onClick={onZoom}
                className={`${styles.image} ${hideImage ? styles.imageHidden : ""}`}
                draggable={false}
              />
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
        </div>

        {isViewingBatch && selectedGroup && selected && (
          <BatchRail
            baseUrl={baseUrl}
            group={selectedGroup}
            selectedFilename={selected.filename}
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
      />
    </section>
  );
}
