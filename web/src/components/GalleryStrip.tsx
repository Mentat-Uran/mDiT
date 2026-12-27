import {
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  findGroupForFilename,
  groupOutputsIntoBatches,
  type OutputGroup,
} from "../batchGroups";
import type { OutputItem } from "../client";
import { resolveApiUrl } from "../client";
import { useI18n } from "../i18n";
import {
  Button,
  IconChevronDown,
  IconFilmstrip,
  IconLayers,
  IconRefresh,
  ScrollArea,
  Tooltip,
  useAnimatedPresence,
} from "../ui";
import styles from "./GalleryStrip.module.scss";

const THUMB_SIZE = 60;
const THUMB_GAP = 8;
const THUMB_STRIDE = THUMB_SIZE + THUMB_GAP;
const TRACK_PAD_X = 14;
const OVERSCAN = 4;
const FALLBACK_VIEWPORT_WIDTH = 960;
const COLLAPSE_MS = 200;

export function computeVisibleThumbRange(
  scrollLeft: number,
  viewportWidth: number,
  totalCount: number,
): { start: number; end: number } {
  if (totalCount <= 0) return { start: 0, end: 0 };
  const effectiveWidth = viewportWidth > 0 ? viewportWidth : FALLBACK_VIEWPORT_WIDTH;
  const rawStart = Math.floor((scrollLeft - TRACK_PAD_X) / THUMB_STRIDE) - OVERSCAN;
  const rawEnd =
    Math.ceil((scrollLeft + effectiveWidth - TRACK_PAD_X) / THUMB_STRIDE) + OVERSCAN;
  const start = Math.max(0, Math.min(totalCount, rawStart));
  const end = Math.max(start, Math.min(totalCount, rawEnd));
  return { start, end };
}

interface GalleryThumbProps {
  baseUrl: string;
  group: OutputGroup;
  active: boolean;
  disabled: boolean;
  batchTooltipPrefix: string;
  onSelect: (item: OutputItem) => void;
}

const GalleryThumb = memo(function GalleryThumb({
  baseUrl,
  group,
  active,
  disabled,
  batchTooltipPrefix,
  onSelect,
}: GalleryThumbProps) {
  const cover = group.cover;
  const thumbSrc = resolveApiUrl(baseUrl, cover.thumb_url ?? cover.url);
  const dims =
    cover.width && cover.height ? ` (${cover.width}×${cover.height})` : "";
  const tooltipText = group.isBatch
    ? `${batchTooltipPrefix} · ${cover.filename}${dims}`
    : `${cover.filename}${dims}`;

  return (
    <Tooltip content={tooltipText}>
      <button
        type="button"
        draggable={false}
        tabIndex={disabled ? -1 : 0}
        className={[
          styles.thumb,
          group.isBatch ? styles.batchThumb : "",
          active ? styles.active : "",
        ]
          .filter(Boolean)
          .join(" ")}
        onClick={() => onSelect(cover)}
        onDragStart={(e) => e.preventDefault()}
      >
        <img
          src={thumbSrc}
          alt={cover.filename}
          width={THUMB_SIZE}
          height={THUMB_SIZE}
          draggable={false}
          decoding="async"
          fetchPriority="low"
        />
        {group.isBatch && (
          <span className={styles.batchBadge} aria-label={`${group.items.length}`}>
            <IconLayers size={9} />
            <span>{group.items.length}</span>
          </span>
        )}
      </button>
    </Tooltip>
  );
});

export interface GalleryStripProps {
  baseUrl: string;
  items: OutputItem[];
  groups?: OutputGroup[];
  selected: OutputItem | null;
  onSelect: (item: OutputItem) => void;
  onRefresh: () => void;
}

export const GalleryStrip = memo(function GalleryStrip({
  baseUrl,
  items,
  groups: groupsProp,
  selected,
  onSelect,
  onRefresh,
}: GalleryStripProps) {
  const { messages, fmt } = useI18n();
  const [collapsed, setCollapsed] = useState(false);
  const { mounted: trayMounted } = useAnimatedPresence(!collapsed, COLLAPSE_MS);

  const groups = useMemo(
    () => groupsProp ?? groupOutputsIntoBatches(items),
    [groupsProp, items],
  );

  const [viewportEl, setViewportEl] = useState<HTMLDivElement | null>(null);
  const savedScrollLeftRef = useRef(0);
  const lastClientWidthRef = useRef(0);
  const groupCountRef = useRef(groups.length);
  groupCountRef.current = groups.length;

  const [range, setRange] = useState<{ start: number; end: number }>(() =>
    computeVisibleThumbRange(0, FALLBACK_VIEWPORT_WIDTH, groups.length),
  );

  const totalWidth =
    groups.length === 0
      ? 0
      : TRACK_PAD_X * 2 +
        groups.length * THUMB_SIZE +
        Math.max(0, groups.length - 1) * THUMB_GAP;

  const syncRangeFromViewport = useCallback((vp: HTMLDivElement | null, count: number) => {
    const left = vp ? vp.scrollLeft : savedScrollLeftRef.current;
    const width = vp?.clientWidth ?? lastClientWidthRef.current;
    if (vp) {
      savedScrollLeftRef.current = left;
      if (width > 0) lastClientWidthRef.current = width;
    }
    const next = computeVisibleThumbRange(left, width, count);
    setRange((prev) =>
      prev.start === next.start && prev.end === next.end ? prev : next,
    );
  }, []);

  // Restore scroll position & compute exact visible window synchronously before paint
  // whenever the tray mounts or group count changes.
  useLayoutEffect(() => {
    const measuredW = viewportEl?.clientWidth ?? 0;
    if (measuredW > 0) lastClientWidthRef.current = measuredW;
    const effectiveW =
      measuredW > 0 ? measuredW : lastClientWidthRef.current || FALLBACK_VIEWPORT_WIDTH;
    const maxScroll = Math.max(0, totalWidth - effectiveW);
    const targetLeft = Math.max(0, Math.min(savedScrollLeftRef.current, maxScroll));
    savedScrollLeftRef.current = targetLeft;
    if (viewportEl && Math.abs(viewportEl.scrollLeft - targetLeft) > 0.5) {
      viewportEl.scrollLeft = targetLeft;
    }
    const next = computeVisibleThumbRange(targetLeft, effectiveW, groups.length);
    setRange((prev) =>
      prev.start === next.start && prev.end === next.end ? prev : next,
    );
  }, [viewportEl, groups.length, totalWidth]);

  // Listen to horizontal scroll and viewport width changes while tray is mounted.
  useEffect(() => {
    if (!viewportEl) return;

    const onScroll = () => {
      syncRangeFromViewport(viewportEl, groupCountRef.current);
    };
    viewportEl.addEventListener("scroll", onScroll, { passive: true });

    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== "undefined") {
      ro = new ResizeObserver(() => {
        const w = viewportEl.clientWidth;
        if (w !== lastClientWidthRef.current) {
          lastClientWidthRef.current = w;
          syncRangeFromViewport(viewportEl, groupCountRef.current);
        }
      });
      ro.observe(viewportEl);
    }

    return () => {
      viewportEl.removeEventListener("scroll", onScroll);
      ro?.disconnect();
    };
  }, [viewportEl, syncRangeFromViewport]);

  const activeGroup = useMemo(
    () => findGroupForFilename(groups, selected?.filename),
    [groups, selected?.filename],
  );
  const activeGroupId = activeGroup?.id ?? null;

  // Keep newly selected group visible when selection changes externally.
  const prevGroupIdRef = useRef<string | null>(activeGroupId);
  useEffect(() => {
    const prev = prevGroupIdRef.current;
    prevGroupIdRef.current = activeGroupId;
    if (!activeGroupId || activeGroupId === prev || collapsed || !viewportEl) {
      return;
    }
    const vpWidth = viewportEl.clientWidth;
    if (vpWidth <= 0) return;
    const idx = groups.findIndex((g) => g.id === activeGroupId);
    if (idx < 0) return;
    const itemLeft = TRACK_PAD_X + idx * THUMB_STRIDE;
    const itemRight = itemLeft + THUMB_SIZE;
    const viewLeft = viewportEl.scrollLeft;
    const viewRight = viewLeft + vpWidth;
    if (itemLeft < viewLeft + TRACK_PAD_X) {
      viewportEl.scrollLeft = Math.max(0, itemLeft - TRACK_PAD_X);
    } else if (itemRight > viewRight - TRACK_PAD_X) {
      viewportEl.scrollLeft = Math.max(0, itemRight - vpWidth + TRACK_PAD_X);
    }
  }, [activeGroupId, groups, collapsed, viewportEl]);

  const handleSelectGroup = useCallback(
    (cover: OutputItem) => {
      // If clicking the already-active batch card, keep the current image inside that batch.
      if (selected && activeGroup?.cover.filename === cover.filename) return;
      onSelect(cover);
    },
    [activeGroup?.cover.filename, onSelect, selected],
  );

  const clampedStart = Math.min(range.start, groups.length);
  const clampedEnd = Math.min(Math.max(clampedStart, range.end), groups.length);
  const visibleGroups = groups.slice(clampedStart, clampedEnd);
  const offsetX = TRACK_PAD_X + clampedStart * THUMB_STRIDE;
  const countLabel =
    items.length > groups.length
      ? `${groups.length} (${items.length})`
      : `${groups.length}`;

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
            <span className={styles.count}>{countLabel}</span>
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

      <div
        className={styles.tray}
        data-state={collapsed ? "closed" : "open"}
        aria-hidden={collapsed}
      >
        <div className={styles.trayInner}>
          {trayMounted && (
            <ScrollArea
              orientation="horizontal"
              className={styles.trackScroll}
              contentClassName={styles.trackContent}
              viewportRef={setViewportEl}
            >
              {groups.length === 0 ? (
                <div className={styles.empty}>{messages.stage.galleryEmpty}</div>
              ) : (
                <div className={styles.trackSpacer} style={{ width: totalWidth }}>
                  <div
                    className={styles.trackWindow}
                    style={{ transform: `translate3d(${offsetX}px, 0, 0)` }}
                  >
                    {visibleGroups.map((group) => (
                      <GalleryThumb
                        key={group.id}
                        baseUrl={baseUrl}
                        group={group}
                        active={activeGroupId === group.id}
                        disabled={collapsed}
                        batchTooltipPrefix={fmt(messages.stage.batchBadgeTooltip, {
                          count: group.items.length,
                        })}
                        onSelect={handleSelectGroup}
                      />
                    ))}
                  </div>
                </div>
              )}
            </ScrollArea>
          )}
        </div>
      </div>
    </div>
  );
});
