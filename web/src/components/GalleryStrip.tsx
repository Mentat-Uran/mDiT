import { useState } from "react";
import type { OutputItem } from "../client";
import { resolveApiUrl } from "../client";
import { useI18n } from "../i18n";
import {
  Button,
  Collapse,
  IconChevronDown,
  IconFilmstrip,
  IconRefresh,
  ScrollArea,
  Tooltip,
} from "../ui";
import styles from "./GalleryStrip.module.scss";

export interface GalleryStripProps {
  baseUrl: string;
  items: OutputItem[];
  selected: OutputItem | null;
  onSelect: (item: OutputItem) => void;
  onRefresh: () => void;
}

export function GalleryStrip({
  baseUrl,
  items,
  selected,
  onSelect,
  onRefresh,
}: GalleryStripProps) {
  const { messages } = useI18n();
  const [collapsed, setCollapsed] = useState(false);

  return (
    <div className={`${styles.strip} ${collapsed ? styles.collapsed : ""}`}>
      <div className={styles.bar}>
        <Tooltip content={messages.stage.toggleGallery}>
          <button
            type="button"
            className={styles.titleBtn}
            onClick={() => setCollapsed((v) => !v)}
            aria-expanded={!collapsed}
          >
            <IconFilmstrip size={13} />
            <span>{messages.stage.galleryTitle}</span>
            <span className={styles.count}>{items.length}</span>
            <IconChevronDown size={13} className={styles.chevron} />
          </button>
        </Tooltip>

        <Button
          variant="ghost"
          size="xs"
          iconOnly
          onClick={onRefresh}
          title={messages.common.refresh}
          aria-label={messages.common.refresh}
        >
          <IconRefresh size={13} />
        </Button>
      </div>

      <Collapse open={!collapsed}>
        <ScrollArea
          orientation="horizontal"
          className={styles.trackScroll}
          contentClassName={styles.track}
        >
          {items.length === 0 ? (
            <div className={styles.empty}>{messages.stage.galleryEmpty}</div>
          ) : (
            items.map((item) => {
              const active = selected?.filename === item.filename;
              return (
                <Tooltip
                  key={item.filename}
                  content={`${item.filename}${
                    item.width && item.height ? ` (${item.width}×${item.height})` : ""
                  }`}
                >
                  <button
                    type="button"
                    draggable={false}
                    tabIndex={collapsed ? -1 : 0}
                    className={`${styles.thumb} ${active ? styles.active : ""}`}
                    onClick={() => onSelect(item)}
                    onDragStart={(e) => e.preventDefault()}
                  >
                    <img
                      src={resolveApiUrl(baseUrl, item.url)}
                      alt={item.filename}
                      draggable={false}
                      loading="lazy"
                      decoding="async"
                    />
                  </button>
                </Tooltip>
              );
            })
          )}
        </ScrollArea>
      </Collapse>
    </div>
  );
}
