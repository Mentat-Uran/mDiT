import { useEffect, useState } from "react";
import type { OutputItem } from "../../client";
import { useI18n } from "../../i18n";
import { formatBytes, formatDurationMs } from "../../imageActions";
import {
  Button,
  IconClose,
  IconCopy,
  IconDownload,
  IconInfo,
  IconTrash,
  IconZoomIn,
  IconZoomOut,
  type PresenceState,
} from "../../ui";
import styles from "../Lightbox.module.scss";

export interface LightboxToolbarProps {
  state: PresenceState;
  item: OutputItem;
  isVideo?: boolean;
  fitMode: boolean;
  scale: number;
  infoOpen: boolean;
  onZoomIn: () => void;
  onZoomOut: () => void;
  onResetFit: () => void;
  onOneToOne: () => void;
  onToggleInfo: () => void;
  onCopy: () => void;
  onSaveAs: () => void;
  onDelete: () => Promise<void>;
  onClose: () => void;
}

export function LightboxToolbar({
  state,
  item,
  isVideo = false,
  fitMode,
  scale,
  infoOpen,
  onZoomIn,
  onZoomOut,
  onResetFit,
  onOneToOne,
  onToggleInfo,
  onCopy,
  onSaveAs,
  onDelete,
  onClose,
}: LightboxToolbarProps) {
  const { messages } = useI18n();
  const [confirmDelete, setConfirmDelete] = useState(false);

  useEffect(() => {
    setConfirmDelete(false);
  }, [item.filename]);

  const displayZoomPct = fitMode ? messages.lightbox.fit : `${Math.round(scale * 100)}%`;

  return (
    <div className={styles.topbar} data-state={state}>
      <div className={styles.titleGroup}>
        <strong>{item.filename}</strong>
        <span>
          {item.width && item.height ? `${item.width}×${item.height}` : ""}
          {" · "}
          {formatBytes(item.size_bytes)}
          {item.meta?.timings?.total_ms !== undefined &&
            ` · ${formatDurationMs(item.meta.timings.total_ms)}`}
        </span>
      </div>

      <div className={styles.controls}>
        {!isVideo && (
          <>
            <div className={styles.zoomPill}>
              <Button
                variant="ghost"
                size="xs"
                iconOnly
                onClick={onZoomOut}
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
                onClick={onZoomIn}
                title={messages.lightbox.zoomIn}
                aria-label={messages.lightbox.zoomIn}
              >
                <IconZoomIn size={14} />
              </Button>
              <Button variant={fitMode ? "primary" : "ghost"} size="xs" onClick={onResetFit}>
                {messages.lightbox.fit}
              </Button>
              <Button
                variant={!fitMode && Math.abs(scale - 1) < 0.01 ? "primary" : "ghost"}
                size="xs"
                onClick={onOneToOne}
              >
                1:1
              </Button>
            </div>

            <div className={styles.sep} />
          </>
        )}

        <Button variant={infoOpen ? "primary" : "ghost"} size="xs" onClick={onToggleInfo}>
          <IconInfo size={14} />
          <span>{messages.lightbox.inspector}</span>
        </Button>

        <Button variant="ghost" size="xs" onClick={onCopy}>
          <IconCopy size={14} />
          <span>{messages.common.copy}</span>
        </Button>
        <Button variant="ghost" size="xs" onClick={onSaveAs}>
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
            void onDelete();
            setConfirmDelete(false);
          }}
          onMouseLeave={() => setConfirmDelete(false)}
        >
          <IconTrash size={14} />
          <span>{confirmDelete ? messages.common.confirmDelete : messages.common.delete}</span>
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
  );
}
