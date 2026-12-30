import {
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent,
  type MutableRefObject,
} from "react";
import type { OutputItem, OutputMetaPatch } from "../client";
import { isVideoOutput, resolveApiUrl } from "../client";
import {
  buildGalleryDisplayEntries,
  buildGallerySections,
  filterGalleryItems,
  itemFavorite,
  itemRating,
  type GalleryGroupBy,
  type GallerySort,
} from "../galleryView";
import { useI18n } from "../i18n";
import {
  Button,
  IconCheck,
  IconCheckSquare,
  IconClose,
  IconGrid,
  IconHeart,
  IconLayers,
  IconMinimize,
  IconRefresh,
  IconSearch,
  IconStar,
  IconTrash,
  ScrollArea,
  Select,
  Tooltip,
} from "../ui";
import { FavoriteButton, StarRating } from "./ImageRatingBar";
import type { FlipRect } from "./lightbox/flip";
import styles from "./GalleryGrid.module.scss";

type CardDensity = "compact" | "medium" | "large";

const DENSITY_MIN_PX: Record<CardDensity, number> = {
  compact: 146,
  medium: 196,
  large: 264,
};

function describeGroupMedia(items: OutputItem[]) {
  const isStoryboard = items.some((x) => Boolean(x.meta?.storyboard));
  const finalItem = items.find((x) => x.meta?.storyboard?.role === "final");
  const hasFinal = Boolean(finalItem);
  const declaredShots = items.find((x) => x.meta?.storyboard?.shot_count)?.meta
    ?.storyboard?.shot_count;
  const countedShots = items.filter((x) => x.meta?.storyboard?.role === "shot").length;
  const shotCount = Math.max(1, declaredShots ?? (countedShots || items.length));
  const totalDurationSec =
    finalItem?.duration_sec ??
    items.reduce((acc, it) => acc + (it.duration_sec ?? 0), 0);
  return { isStoryboard, hasFinal, shotCount, totalDurationSec };
}

function cardThumbUrl(baseUrl: string, item: OutputItem): string {
  const encoded = encodeURIComponent(item.filename);
  const v = item.modified_ms ? `&v=${item.modified_ms}` : "";
  return resolveApiUrl(baseUrl, `/v1/outputs/${encoded}?thumb=320${v}`);
}

export interface GalleryGridProps {
  baseUrl: string;
  items: OutputItem[];
  selected: OutputItem | null;
  hiddenFilename?: string | null;
  anchorGetterRef?: MutableRefObject<((filename: string) => FlipRect | null) | null>;
  onOpenLightbox: (item: OutputItem) => void;
  onClose: () => void;
  onRefresh: () => void;
  onUpdateMeta: (filename: string, patch: OutputMetaPatch) => Promise<void>;
  onUpdateMetaBatch: (filenames: string[], patch: OutputMetaPatch) => Promise<void>;
  onDeleteBatch: (items: OutputItem[]) => Promise<void>;
}

export const GalleryGrid = memo(function GalleryGrid({
  baseUrl,
  items,
  selected,
  hiddenFilename = null,
  anchorGetterRef,
  onOpenLightbox,
  onClose,
  onRefresh,
  onUpdateMeta,
  onUpdateMetaBatch,
  onDeleteBatch,
}: GalleryGridProps) {
  const { messages, fmt } = useI18n();
  const [sort, setSort] = useState<GallerySort>("newest");
  const [groupBy, setGroupBy] = useState<GalleryGroupBy>("date");
  const [favoritesOnly, setFavoritesOnly] = useState(false);
  const [minRating, setMinRating] = useState(0);
  const [query, setQuery] = useState("");
  const [density, setDensity] = useState<CardDensity>("medium");

  const [selectMode, setSelectMode] = useState(false);
  const [selectedNames, setSelectedNames] = useState<Set<string>>(() => new Set());
  const [expandedBatchIds, setExpandedBatchIds] = useState<Set<string>>(() => new Set());
  const [confirmDelete, setConfirmDelete] = useState(false);
  const lastClickedRef = useRef<string | null>(null);
  const [scrollViewportEl, setScrollViewportEl] = useState<HTMLDivElement | null>(null);
  const activeCardRef = useRef<HTMLDivElement | null>(null);
  const hasAutoScrolledRef = useRef(false);
  const cardImgRefs = useRef<Map<string, HTMLImageElement>>(new Map());

  const bindCardImg = useCallback(
    (filename: string) => (el: HTMLImageElement | null) => {
      if (el) cardImgRefs.current.set(filename, el);
      else cardImgRefs.current.delete(filename);
    },
    [],
  );

  // Expose live thumbnail rect for Lightbox shared-element open/close FLIP animation.
  useEffect(() => {
    if (!anchorGetterRef) return;
    anchorGetterRef.current = (filename: string): FlipRect | null => {
      const img = cardImgRefs.current.get(filename);
      if (!img) return null;
      const rect = img.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      if (scrollViewportEl) {
        const vpRect = scrollViewportEl.getBoundingClientRect();
        if (
          vpRect.height > 0 &&
          (rect.bottom <= vpRect.top + 8 || rect.top >= vpRect.bottom - 8)
        ) {
          return null;
        }
      }
      return {
        left: rect.left,
        top: rect.top,
        width: rect.width,
        height: rect.height,
        fit: "cover",
        borderRadius: 10,
      };
    };
    return () => {
      anchorGetterRef.current = null;
    };
  }, [anchorGetterRef, scrollViewportEl]);

  const toggleExpandBatch = useCallback((batchId: string) => {
    setExpandedBatchIds((prev) => {
      const next = new Set(prev);
      if (next.has(batchId)) next.delete(batchId);
      else next.add(batchId);
      return next;
    });
  }, []);

  const filtered = useMemo(
    () => filterGalleryItems(items, { favoritesOnly, minRating, query }),
    [favoritesOnly, items, minRating, query],
  );

  const sectionLabels = useMemo(
    () => ({
      today: messages.gallery.today,
      yesterday: messages.gallery.yesterday,
      unknownRecipe: messages.gallery.unknownRecipe,
      unrated: messages.gallery.unrated,
      ratingLabel: (stars: number) => fmt(messages.gallery.ratingSection, { stars }),
    }),
    [fmt, messages.gallery],
  );

  const sections = useMemo(
    () => buildGallerySections(filtered, sort, groupBy, sectionLabels),
    [filtered, groupBy, sectionLabels, sort],
  );

  const sectionsWithEntries = useMemo(
    () =>
      sections.map((section) => ({
        section,
        entries: buildGalleryDisplayEntries(section.items, expandedBatchIds),
      })),
    [expandedBatchIds, sections],
  );

  const flatOrdered = useMemo(
    () =>
      sectionsWithEntries.flatMap(({ entries }) =>
        entries.flatMap((entry) =>
          entry.kind === "batch"
            ? entry.items
            : entry.kind === "item"
              ? [entry.item]
              : [],
        ),
      ),
    [sectionsWithEntries],
  );

  // Scroll to the currently selected image (or its batch card) once on entry.
  useLayoutEffect(() => {
    if (hasAutoScrolledRef.current || !scrollViewportEl || !activeCardRef.current) {
      return;
    }
    hasAutoScrolledRef.current = true;
    const vp = scrollViewportEl;
    const card = activeCardRef.current;

    const centerActiveCard = () => {
      const vpH = vp.clientHeight;
      const maxScroll = Math.max(0, vp.scrollHeight - vpH);
      if (vpH <= 0 || maxScroll <= 0) {
        card.scrollIntoView?.({ block: "center", inline: "nearest" });
        return;
      }
      const vpRect = vp.getBoundingClientRect();
      const cardRect = card.getBoundingClientRect();
      const scaleY = vpRect.height > 0 ? vpRect.height / vpH : 1;
      const cardTopInVp = (cardRect.top - vpRect.top) / scaleY;
      const cardH = cardRect.height / scaleY;
      const targetTop = vp.scrollTop + cardTopInVp - (vpH - cardH) / 2;
      vp.scrollTop = Math.max(0, Math.min(maxScroll, targetTop));
    };

    centerActiveCard();
    // Re-check once after content-visibility lays out rows around the jumped position.
    const rafId = window.requestAnimationFrame(() => {
      if (!activeCardRef.current || activeCardRef.current !== card) return;
      const vpRect = vp.getBoundingClientRect();
      const cardRect = card.getBoundingClientRect();
      if (cardRect.top < vpRect.top || cardRect.bottom > vpRect.bottom) {
        centerActiveCard();
      }
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [scrollViewportEl, selected?.filename]);

  // Drop stale selections when items are deleted or filtered out.
  useEffect(() => {
    const present = new Set(items.map((x) => x.filename));
    setSelectedNames((prev) => {
      let changed = false;
      const next = new Set<string>();
      for (const name of prev) {
        if (present.has(name)) next.add(name);
        else changed = true;
      }
      return changed ? next : prev;
    });
  }, [items]);

  // Esc exits selection mode first, then collapses back to preview.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      const target = e.target;
      if (
        target instanceof HTMLElement &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.closest('[role="dialog"]'))
      ) {
        return;
      }
      e.preventDefault();
      if (selectedNames.size > 0 || selectMode) {
        setSelectedNames(new Set());
        setSelectMode(false);
        setConfirmDelete(false);
      } else {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose, selectMode, selectedNames.size]);

  const toggleSelectItem = useCallback(
    (filename: string, shiftKey: boolean) => {
      setConfirmDelete(false);
      setSelectedNames((prev) => {
        const next = new Set(prev);
        if (shiftKey && lastClickedRef.current) {
          const a = flatOrdered.findIndex((x) => x.filename === lastClickedRef.current);
          const b = flatOrdered.findIndex((x) => x.filename === filename);
          if (a >= 0 && b >= 0) {
            const [lo, hi] = a <= b ? [a, b] : [b, a];
            for (let i = lo; i <= hi; i++) {
              next.add(flatOrdered[i].filename);
            }
            return next;
          }
        }
        if (next.has(filename)) next.delete(filename);
        else next.add(filename);
        return next;
      });
      lastClickedRef.current = filename;
    },
    [flatOrdered],
  );

  const toggleSelectBatch = useCallback((batchItems: OutputItem[]) => {
    setConfirmDelete(false);
    setSelectedNames((prev) => {
      const next = new Set(prev);
      const allSelected = batchItems.every((x) => next.has(x.filename));
      for (const it of batchItems) {
        if (allSelected) next.delete(it.filename);
        else next.add(it.filename);
      }
      return next;
    });
    if (batchItems.length > 0) {
      lastClickedRef.current = batchItems[batchItems.length - 1].filename;
    }
  }, []);

  const handleBatchCardClick = useCallback(
    (batchId: string, batchItems: OutputItem[], e: MouseEvent) => {
      if (selectMode || selectedNames.size > 0 || e.ctrlKey || e.metaKey || e.shiftKey) {
        if (!selectMode) setSelectMode(true);
        toggleSelectBatch(batchItems);
        return;
      }
      toggleExpandBatch(batchId);
    },
    [selectMode, selectedNames.size, toggleExpandBatch, toggleSelectBatch],
  );

  const handleCardClick = useCallback(
    (item: OutputItem, e: MouseEvent) => {
      if (selectMode || selectedNames.size > 0 || e.ctrlKey || e.metaKey || e.shiftKey) {
        if (!selectMode) setSelectMode(true);
        toggleSelectItem(item.filename, e.shiftKey);
        return;
      }
      onOpenLightbox(item);
    },
    [onOpenLightbox, selectMode, selectedNames.size, toggleSelectItem],
  );

  const handleSelectAllVisible = () => {
    setConfirmDelete(false);
    setSelectMode(true);
    setSelectedNames(new Set(flatOrdered.map((x) => x.filename)));
  };

  const handleSelectSection = (sectionItems: OutputItem[]) => {
    setConfirmDelete(false);
    setSelectMode(true);
    setSelectedNames((prev) => {
      const next = new Set(prev);
      const allSelected = sectionItems.every((x) => next.has(x.filename));
      for (const it of sectionItems) {
        if (allSelected) next.delete(it.filename);
        else next.add(it.filename);
      }
      return next;
    });
  };

  const selectedItems = useMemo(
    () => items.filter((x) => selectedNames.has(x.filename)),
    [items, selectedNames],
  );

  const handleBatchFav = async (favorite: boolean) => {
    if (selectedItems.length === 0) return;
    await onUpdateMetaBatch(
      selectedItems.map((x) => x.filename),
      { favorite },
    );
  };

  const handleBatchDelete = async () => {
    if (selectedItems.length === 0) return;
    if (!confirmDelete) {
      setConfirmDelete(true);
      return;
    }
    setConfirmDelete(false);
    await onDeleteBatch(selectedItems);
    setSelectedNames(new Set());
  };

  const hasFilters = favoritesOnly || minRating > 0 || query.trim().length > 0;
  const resetFilters = () => {
    setFavoritesOnly(false);
    setMinRating(0);
    setQuery("");
  };

  const sortOptions = [
    { value: "newest", label: messages.gallery.sortNewest },
    { value: "oldest", label: messages.gallery.sortOldest },
    { value: "rating_desc", label: messages.gallery.sortRatingDesc },
    { value: "name_asc", label: messages.gallery.sortNameAsc },
    { value: "resolution_desc", label: messages.gallery.sortResolutionDesc },
  ];

  const groupOptions = [
    { value: "date", label: messages.gallery.groupDate },
    { value: "none", label: messages.gallery.groupNone },
    { value: "recipe", label: messages.gallery.groupRecipe },
    { value: "rating", label: messages.gallery.groupRating },
  ];

  const ratingFilterOptions = [
    { value: "0", label: messages.gallery.allRatings },
    { value: "5", label: fmt(messages.gallery.minStars, { stars: 5 }) },
    { value: "4", label: fmt(messages.gallery.minStars, { stars: 4 }) },
    { value: "3", label: fmt(messages.gallery.minStars, { stars: 3 }) },
    { value: "2", label: fmt(messages.gallery.minStars, { stars: 2 }) },
    { value: "1", label: fmt(messages.gallery.minStars, { stars: 1 }) },
  ];

  const showBatchBar = selectMode || selectedNames.size > 0;

  return (
    <div className={styles.gallery} data-testid="gallery-grid">
      <div className={styles.header}>
        <div className={styles.headerLeft}>
          <div className={styles.titleGroup}>
            <IconGrid size={15} />
            <span>{messages.gallery.title}</span>
          </div>
          <span className={styles.countBadge}>
            {hasFilters ? `${filtered.length} / ${items.length}` : `${items.length}`}
          </span>
          <Button variant="secondary" size="sm" onClick={onClose}>
            <IconMinimize size={13} />
            <span>{messages.gallery.backToPreview}</span>
          </Button>
        </div>

        <div className={styles.headerControls}>
          <div className={styles.searchWrap}>
            <IconSearch size={13} className={styles.searchIcon} />
            <input
              type="text"
              className={`${styles.searchInput} ${
                query ? styles.searchInputWithClear : ""
              }`}
              placeholder={messages.gallery.searchPlaceholder}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              aria-label={messages.gallery.searchPlaceholder}
            />
            {query && (
              <button
                type="button"
                className={styles.searchClear}
                onClick={() => setQuery("")}
                aria-label={messages.common.clear}
              >
                <IconClose size={11} />
              </button>
            )}
          </div>

          <button
            type="button"
            className={`${styles.favFilterBtn} ${
              favoritesOnly ? styles.favFilterActive : ""
            }`}
            aria-pressed={favoritesOnly}
            onClick={() => setFavoritesOnly((v) => !v)}
          >
            <IconHeart size={13} filled={favoritesOnly} />
            <span>{messages.gallery.favoritesOnly}</span>
          </button>

          <div className={styles.selectControl}>
            <Select
              compact
              className={styles.selectTrigger}
              ariaLabel={messages.gallery.ratingLabel}
              value={String(minRating)}
              options={ratingFilterOptions}
              onChange={(v) => setMinRating(Number(v) || 0)}
            />
          </div>

          <div className={styles.selectControl}>
            <Select
              compact
              className={styles.selectTrigger}
              ariaLabel={messages.gallery.groupLabel}
              value={groupBy}
              options={groupOptions}
              onChange={(v) => setGroupBy(v as GalleryGroupBy)}
            />
          </div>

          <div className={styles.selectControl}>
            <Select
              compact
              className={styles.selectTrigger}
              ariaLabel={messages.gallery.sortLabel}
              value={sort}
              options={sortOptions}
              onChange={(v) => setSort(v as GallerySort)}
            />
          </div>

          <div className={styles.densityGroup} role="group" aria-label="Grid size">
            {(
              [
                ["compact", messages.gallery.densityCompact],
                ["medium", messages.gallery.densityMedium],
                ["large", messages.gallery.densityLarge],
              ] as const
            ).map(([key, lbl]) => (
              <button
                key={key}
                type="button"
                className={`${styles.densityBtn} ${
                  density === key ? styles.densityActive : ""
                }`}
                onClick={() => setDensity(key)}
                aria-pressed={density === key}
              >
                {lbl}
              </button>
            ))}
          </div>

          <Button
            variant={selectMode ? "primary" : "secondary"}
            size="sm"
            onClick={() => {
              setConfirmDelete(false);
              if (selectMode) {
                setSelectMode(false);
                setSelectedNames(new Set());
              } else {
                setSelectMode(true);
              }
            }}
          >
            <IconCheckSquare size={13} />
            <span>
              {selectMode ? messages.gallery.doneSelecting : messages.gallery.selectMode}
            </span>
          </Button>

          <Tooltip content={messages.common.refresh}>
            <Button
              variant="ghost"
              size="sm"
              iconOnly
              onClick={onRefresh}
              aria-label={messages.common.refresh}
            >
              <IconRefresh size={14} />
            </Button>
          </Tooltip>
        </div>
      </div>

      {showBatchBar && (
        <div className={styles.batchBar} data-testid="gallery-batch-bar">
          <div className={styles.batchLeft}>
            <span className={styles.batchCount}>
              {fmt(messages.gallery.selectedCount, { count: selectedItems.length })}
            </span>
            <Button
              variant="ghost"
              size="xs"
              disabled={flatOrdered.length === 0}
              onClick={handleSelectAllVisible}
            >
              {messages.gallery.selectAll}
            </Button>
            {selectedNames.size > 0 && (
              <Button
                variant="ghost"
                size="xs"
                onClick={() => {
                  setConfirmDelete(false);
                  setSelectedNames(new Set());
                }}
              >
                {messages.gallery.clearSelection}
              </Button>
            )}
          </div>

          <div className={styles.batchActions}>
            <Button
              variant="secondary"
              size="xs"
              disabled={selectedItems.length === 0}
              onClick={() => void handleBatchFav(true)}
            >
              <IconHeart size={12} filled />
              <span>{messages.gallery.batchFavorite}</span>
            </Button>
            <Button
              variant="secondary"
              size="xs"
              disabled={selectedItems.length === 0}
              onClick={() => void handleBatchFav(false)}
            >
              <IconHeart size={12} />
              <span>{messages.gallery.batchUnfavorite}</span>
            </Button>
            <Button
              variant="danger"
              size="xs"
              disabled={selectedItems.length === 0}
              onClick={() => void handleBatchDelete()}
            >
              <IconTrash size={12} />
              <span>
                {confirmDelete
                  ? fmt(messages.gallery.confirmBatchDelete, {
                      count: selectedItems.length,
                    })
                  : fmt(messages.gallery.batchDelete, {
                      count: selectedItems.length,
                    })}
              </span>
            </Button>
          </div>
        </div>
      )}

      <ScrollArea
        className={styles.scroll}
        contentClassName={styles.scrollContent}
        viewportRef={setScrollViewportEl}
      >
        {sections.length === 0 ? (
          <div className={styles.emptyState}>
            <span>
              {hasFilters ? messages.gallery.noMatches : messages.stage.galleryEmpty}
            </span>
            {hasFilters && (
              <Button variant="secondary" size="xs" onClick={resetFilters}>
                {messages.gallery.resetFilters}
              </Button>
            )}
          </div>
        ) : (
          sectionsWithEntries.map(({ section, entries }) => (
            <div key={section.id} className={styles.section}>
              {section.label && (
                <div className={styles.sectionHead}>
                  <div className={styles.sectionTitle}>
                    <span>{section.label}</span>
                    <span className={styles.sectionCount}>({section.items.length})</span>
                  </div>
                  {showBatchBar && (
                    <Button
                      variant="ghost"
                      size="xs"
                      onClick={() => handleSelectSection(section.items)}
                    >
                      {messages.gallery.selectGroup}
                    </Button>
                  )}
                </div>
              )}

              <div
                className={styles.grid}
                style={{ ["--card-min" as string]: `${DENSITY_MIN_PX[density]}px` }}
              >
                {entries.map((entry) => {
                  if (entry.kind === "batch_collapse") {
                    const cover = entry.cover;
                    const gm = describeGroupMedia(entry.items);
                    const collapseTitle = gm.isStoryboard
                      ? messages.gallery.collapseStoryboard
                      : messages.gallery.collapseBatch;
                    const groupCountLabel = gm.isStoryboard
                      ? fmt(messages.gallery.storyboardExpandHint, {
                          shots: gm.shotCount,
                        })
                      : fmt(messages.gallery.batchExpandHint, {
                          count: entry.items.length,
                        });
                    return (
                      <button
                        key={`batch-collapse:${entry.batchId}`}
                        type="button"
                        data-testid={`gallery-batch-collapse-${entry.batchId}`}
                        className={`${styles.card} ${styles.cardBatchCollapse}`}
                        aria-label={collapseTitle}
                        onClick={() => toggleExpandBatch(entry.batchId)}
                      >
                        <div className={styles.mediaWrap}>
                          <img
                            src={cardThumbUrl(baseUrl, cover)}
                            alt=""
                            aria-hidden="true"
                            loading="lazy"
                            decoding="async"
                            draggable={false}
                            className={styles.collapseBlurImg}
                          />
                          <div className={styles.collapseOverlay}>
                            <span className={styles.collapseIconRing}>
                              <IconLayers size={18} />
                            </span>
                            <span className={styles.collapseTitle}>
                              {collapseTitle}
                            </span>
                            <span className={styles.collapseCount}>
                              {groupCountLabel}
                            </span>
                          </div>
                        </div>

                        <div className={styles.cardMeta}>
                          <div className={styles.cardTopRow}>
                            <span className={styles.cardName} title={cover.filename}>
                              {cover.filename}
                            </span>
                            <span className={styles.cardDims}>
                              {gm.isStoryboard
                                ? `${messages.stage.storyboardFinalBadge} + ${gm.shotCount}`
                                : entry.items.length}
                            </span>
                          </div>

                          <div className={styles.cardFootRow}>
                            <span className={styles.batchExpandChip}>
                              <IconLayers size={10} />
                              <span>{messages.gallery.batchCollapseHint}</span>
                            </span>
                            {cover.meta?.recipe && (
                              <span className={styles.recipeTag}>
                                {cover.meta.recipe}
                              </span>
                            )}
                          </div>
                        </div>
                      </button>
                    );
                  }

                  if (entry.kind === "batch") {
                    const cover = entry.cover;
                    const gm = describeGroupMedia(entry.items);
                    const allChecked = entry.items.every((x) =>
                      selectedNames.has(x.filename),
                    );
                    const someChecked =
                      !allChecked &&
                      entry.items.some((x) => selectedNames.has(x.filename));
                    const isCurrent = entry.items.some(
                      (x) => x.filename === selected?.filename,
                    );
                    const allFav = entry.items.every(itemFavorite);
                    const anyFav = entry.items.some(itemFavorite);
                    const maxRating = entry.items.reduce(
                      (best, it) => Math.max(best, itemRating(it)),
                      0,
                    );
                    const dims =
                      cover.width && cover.height
                        ? `${cover.width}×${cover.height}`
                        : "";
                    const expandTip = gm.isStoryboard
                      ? fmt(messages.gallery.expandStoryboard, {
                          shots: gm.shotCount,
                        })
                      : fmt(messages.gallery.expandBatch, {
                          count: entry.items.length,
                        });
                    const expandHint = gm.isStoryboard
                      ? fmt(messages.gallery.storyboardExpandHint, {
                          shots: gm.shotCount,
                        })
                      : fmt(messages.gallery.batchExpandHint, {
                          count: entry.items.length,
                        });
                    const stackBadgeText = gm.isStoryboard
                      ? gm.totalDurationSec > 0
                        ? `${gm.totalDurationSec.toFixed(1)}s`
                        : ""
                      : `${entry.items.length}`;

                    const isHiddenAnchor = hiddenFilename === cover.filename;

                    return (
                      <div
                        key={`batch:${entry.batchId}`}
                        ref={isCurrent ? activeCardRef : undefined}
                        data-testid={`gallery-batch-card-${entry.batchId}`}
                        className={[
                          styles.card,
                          styles.cardBatchStack,
                          isCurrent && !showBatchBar ? styles.cardActive : "",
                          allChecked || someChecked ? styles.cardSelected : "",
                          isHiddenAnchor ? styles.cardAnchorHidden : "",
                        ]
                          .filter(Boolean)
                          .join(" ")}
                        onClick={(e) =>
                          handleBatchCardClick(entry.batchId, entry.items, e)
                        }
                      >
                        <div className={styles.mediaWrap}>
                          <button
                            type="button"
                            className={[
                              styles.checkBtn,
                              showBatchBar || someChecked ? styles.checkBtnVisible : "",
                              allChecked ? styles.checkBtnChecked : "",
                              someChecked ? styles.checkBtnPartial : "",
                            ]
                              .filter(Boolean)
                              .join(" ")}
                            aria-label={expandTip}
                            aria-pressed={allChecked}
                            onClick={(e) => {
                              e.stopPropagation();
                              if (!selectMode) setSelectMode(true);
                              toggleSelectBatch(entry.items);
                            }}
                          >
                            {allChecked ? (
                              <IconCheck size={13} />
                            ) : someChecked ? (
                              <span className={styles.partialDash} />
                            ) : null}
                          </button>

                          <div
                            className={`${styles.favSlot} ${
                              anyFav ? styles.favSlotVisible : ""
                            }`}
                          >
                            <FavoriteButton
                              active={anyFav}
                              overlay
                              stopPropagation
                              onToggle={() =>
                                void onUpdateMetaBatch(
                                  entry.items.map((x) => x.filename),
                                  { favorite: !allFav },
                                )
                              }
                            />
                          </div>

                          <img
                            ref={bindCardImg(cover.filename)}
                            src={cardThumbUrl(baseUrl, cover)}
                            alt={cover.filename}
                            loading="lazy"
                            decoding="async"
                            draggable={false}
                            className={isHiddenAnchor ? styles.thumbHidden : undefined}
                          />

                          {stackBadgeText && (
                            <Tooltip content={expandTip}>
                              <span className={styles.batchStackBadge}>
                                {!gm.isStoryboard && <IconLayers size={11} />}
                                <span>{stackBadgeText}</span>
                              </span>
                            </Tooltip>
                          )}
                        </div>

                        <div className={styles.cardMeta}>
                          <div className={styles.cardTopRow}>
                            <span className={styles.cardName} title={cover.filename}>
                              {cover.filename}
                            </span>
                            {dims && <span className={styles.cardDims}>{dims}</span>}
                          </div>

                          <div className={styles.cardFootRow}>
                            <div className={styles.batchFootLeft}>
                              <span className={styles.batchExpandChip}>
                                <IconLayers size={10} />
                                <span>{expandHint}</span>
                              </span>
                              {maxRating > 0 && (
                                <span className={styles.batchMaxRating}>
                                  <IconStar size={10} filled />
                                  <span>{maxRating}</span>
                                </span>
                              )}
                            </div>
                            {cover.meta?.recipe && (
                              <span className={styles.recipeTag}>
                                {cover.meta.recipe}
                              </span>
                            )}
                          </div>
                        </div>
                      </div>
                    );
                  }

                  const { item, expandedFromBatchId, batchIndex, batchSize } = entry;
                  const sb = item.meta?.storyboard;
                  const isChecked = selectedNames.has(item.filename);
                  const isCurrent = selected?.filename === item.filename;
                  const fav = itemFavorite(item);
                  const rating = itemRating(item);
                  const dims =
                    item.width && item.height ? `${item.width}×${item.height}` : "";
                  const durTag = item.duration_sec
                    ? `${item.duration_sec.toFixed(1)}s`
                    : null;

                  const isHiddenAnchor = hiddenFilename === item.filename;

                  return (
                    <div
                      key={item.filename}
                      ref={isCurrent ? activeCardRef : undefined}
                      className={[
                        styles.card,
                        expandedFromBatchId ? styles.cardBatchMember : "",
                        isCurrent && !showBatchBar ? styles.cardActive : "",
                        isChecked ? styles.cardSelected : "",
                        isHiddenAnchor ? styles.cardAnchorHidden : "",
                      ]
                        .filter(Boolean)
                        .join(" ")}
                      style={
                        expandedFromBatchId && batchIndex !== undefined
                          ? { animationDelay: `${Math.min(batchIndex * 24, 140)}ms` }
                          : undefined
                      }
                      onClick={(e) => handleCardClick(item, e)}
                    >
                      <div className={styles.mediaWrap}>
                        <button
                          type="button"
                          className={[
                            styles.checkBtn,
                            showBatchBar ? styles.checkBtnVisible : "",
                            isChecked ? styles.checkBtnChecked : "",
                          ]
                            .filter(Boolean)
                            .join(" ")}
                          aria-label={item.filename}
                          aria-pressed={isChecked}
                          onClick={(e) => {
                            e.stopPropagation();
                            if (!selectMode) setSelectMode(true);
                            toggleSelectItem(item.filename, e.shiftKey);
                          }}
                        >
                          {isChecked && <IconCheck size={13} />}
                        </button>

                        <div
                          className={`${styles.favSlot} ${
                            fav ? styles.favSlotVisible : ""
                          }`}
                        >
                          <FavoriteButton
                            active={fav}
                            overlay
                            stopPropagation
                            onToggle={() =>
                              void onUpdateMeta(item.filename, { favorite: !fav })
                            }
                          />
                        </div>

                        <img
                          ref={bindCardImg(item.filename)}
                          src={cardThumbUrl(baseUrl, item)}
                          alt={item.filename}
                          loading="lazy"
                          decoding="async"
                          draggable={false}
                          className={isHiddenAnchor ? styles.thumbHidden : undefined}
                        />

                        {sb?.role === "final" ? (
                          <span
                            className={`${styles.batchMemberBadge} ${styles.storyboardFinalBadge}`}
                            aria-hidden="true"
                          >
                            {durTag
                              ? `${messages.stage.storyboardFinalBadge} · ${durTag}`
                              : messages.stage.storyboardFinalBadge}
                          </span>
                        ) : sb?.role === "shot" && sb.shot_index ? (
                          <span className={styles.batchMemberBadge} aria-hidden="true">
                            {durTag ? `S${sb.shot_index} · ${durTag}` : `S${sb.shot_index}`}
                          </span>
                        ) : expandedFromBatchId &&
                          batchIndex !== undefined &&
                          batchSize !== undefined ? (
                          <span className={styles.batchMemberBadge} aria-hidden="true">
                            {batchIndex + 1}/{batchSize}
                          </span>
                        ) : isVideoOutput(item) && durTag ? (
                          <span className={styles.batchMemberBadge} aria-hidden="true">
                            {durTag}
                          </span>
                        ) : null}
                      </div>

                      <div className={styles.cardMeta}>
                        <div className={styles.cardTopRow}>
                          <span className={styles.cardName} title={item.filename}>
                            {item.filename}
                          </span>
                          {dims && <span className={styles.cardDims}>{dims}</span>}
                        </div>

                        <div className={styles.cardFootRow}>
                          <StarRating
                            value={rating}
                            size="sm"
                            stopPropagation
                            onChange={(next) =>
                              void onUpdateMeta(item.filename, { rating: next })
                            }
                          />
                          {item.meta?.recipe && (
                            <span className={styles.recipeTag}>{item.meta.recipe}</span>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ))
        )}
      </ScrollArea>
    </div>
  );
});
