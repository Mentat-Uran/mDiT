import { useState, type RefObject } from "react";
import type { OutputItem } from "../api";
import { resolveApiUrl } from "../api";
import { useI18n } from "../i18n";
import { formatDurationMs } from "../imageActions";
import {
  Button,
  DropdownMenu,
  IconCopy,
  IconDownload,
  IconImage,
  IconMaximize,
  IconMore,
  IconReuse,
  IconSpark,
  IconTrash,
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
  onReuseParams: (item: OutputItem) => void;
  onCopyText: (label: string, text: string) => void;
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
  onReuseParams,
  onCopyText,
}: CanvasStageProps) {
  const { messages } = useI18n();
  const [confirmDelete, setConfirmDelete] = useState(false);

  const selectedUrl = selected ? resolveApiUrl(baseUrl, selected.url) : null;
  const meta = selected?.meta;
  const metaParams = meta?.params;
  const metaPrompt =
    (typeof metaParams?.prompt === "string" ? metaParams.prompt : undefined) ??
    meta?.prompt ??
    "";
  const canReuse = Boolean(metaParams && Object.keys(metaParams).length > 0);
  const requestJson =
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
              return;
            }
            setConfirmDelete(false);
            void onDelete(selected);
          },
        },
      ]
    : [];

  const metaBits: string[] = [];
  if (selected?.width && selected?.height) {
    metaBits.push(`${selected.width}×${selected.height}`);
  }
  if (meta?.timings?.total_ms !== undefined) {
    metaBits.push(formatDurationMs(meta.timings.total_ms));
  }

  return (
    <section className={styles.stage}>
      <div className={styles.viewport}>
        {isGenerating && <div className={styles.generatingBar} aria-hidden="true" />}

        {selected && (
          <div className={styles.floatingTop}>
            <div className={styles.infoPill}>
              <span className={styles.filename} title={selected.filename}>
                {selected.filename}
              </span>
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
          <div
            className={styles.frame}
            onClick={onZoom}
            title={messages.stage.zoomPreview}
          >
            <img
              ref={imageRef}
              key={selected.filename}
              src={selectedUrl}
              alt={selected.filename}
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

      <GalleryStrip
        baseUrl={baseUrl}
        items={items}
        selected={selected}
        onSelect={(item) => {
          setConfirmDelete(false);
          onSelect(item);
        }}
        onRefresh={onRefresh}
      />
    </section>
  );
}
