import { useState } from "react";
import type { OutputItem } from "../api";
import { resolveApiUrl } from "../api";
import { useI18n } from "../i18n";
import { Button, Collapse, IconChevronDown, IconFilmstrip, IconRefresh, ScrollArea } from "../ui";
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
        <button
          type="button"
          className={styles.titleBtn}
          onClick={() => setCollapsed((v) => !v)}
          aria-expanded={!collapsed}
          title={messages.stage.toggleGallery}
        >
          <IconFilmstrip size={13} />
          <span>{messages.stage.galleryTitle}</span>
          <span className={styles.count}>{items.length}</span>
          <IconChevronDown size={13} className={styles.chevron} />
        </button>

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
                <button
                  key={item.filename}
                  type="button"
                  tabIndex={collapsed ? -1 : 0}
                  className={`${styles.thumb} ${active ? styles.active : ""}`}
                  onClick={() => onSelect(item)}
                  title={`${item.filename}${
                    item.width && item.height ? ` (${item.width}×${item.height})` : ""
                  }`}
                >
                  <img
                    src={resolveApiUrl(baseUrl, item.url)}
                    alt={item.filename}
                    loading="lazy"
                    decoding="async"
                  />
                </button>
              );
            })
          )}
        </ScrollArea>
      </Collapse>
    </div>
  );
}
