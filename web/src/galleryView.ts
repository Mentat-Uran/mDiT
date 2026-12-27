import type { OutputItem } from "./client";
import { extractPromptText } from "./outputMeta";

export type GallerySort =
  | "newest"
  | "oldest"
  | "rating_desc"
  | "name_asc"
  | "resolution_desc";

export type GalleryGroupBy = "date" | "none" | "recipe" | "rating";

export interface GalleryFilter {
  favoritesOnly: boolean;
  minRating: number;
  query: string;
}

export interface GallerySection {
  id: string;
  label: string;
  kind: "flat" | "date" | "recipe" | "rating";
  items: OutputItem[];
}

export interface GallerySectionLabels {
  today: string;
  yesterday: string;
  unknownRecipe: string;
  unrated: string;
  ratingLabel: (stars: number) => string;
}

export function itemTimestamp(item: OutputItem): number {
  const created = item.meta?.created_at_ms;
  if (typeof created === "number" && created > 0) return created;
  return item.modified_ms || 0;
}

export function itemRating(item: OutputItem): number {
  const r = item.rating ?? 0;
  return Number.isFinite(r) ? Math.max(0, Math.min(5, Math.round(r))) : 0;
}

export function itemFavorite(item: OutputItem): boolean {
  return Boolean(item.favorite);
}

export function filterGalleryItems(
  items: OutputItem[],
  filter: GalleryFilter,
): OutputItem[] {
  const q = filter.query.trim().toLowerCase();
  return items.filter((item) => {
    if (filter.favoritesOnly && !itemFavorite(item)) return false;
    if (filter.minRating > 0 && itemRating(item) < filter.minRating) return false;
    if (q) {
      const nameMatch = item.filename.toLowerCase().includes(q);
      const promptMatch = extractPromptText(item.meta).toLowerCase().includes(q);
      const recipeMatch = (item.meta?.recipe ?? "").toLowerCase().includes(q);
      if (!nameMatch && !promptMatch && !recipeMatch) return false;
    }
    return true;
  });
}

export function sortGalleryItems(
  items: OutputItem[],
  sort: GallerySort,
): OutputItem[] {
  const list = [...items];
  list.sort((a, b) => {
    switch (sort) {
      case "oldest":
        return itemTimestamp(a) - itemTimestamp(b) || a.filename.localeCompare(b.filename);
      case "rating_desc": {
        const rd = itemRating(b) - itemRating(a);
        if (rd !== 0) return rd;
        const fd = Number(itemFavorite(b)) - Number(itemFavorite(a));
        if (fd !== 0) return fd;
        return itemTimestamp(b) - itemTimestamp(a);
      }
      case "name_asc":
        return a.filename.localeCompare(b.filename);
      case "resolution_desc": {
        const pa = (a.width ?? 0) * (a.height ?? 0);
        const pb = (b.width ?? 0) * (b.height ?? 0);
        if (pb !== pa) return pb - pa;
        return itemTimestamp(b) - itemTimestamp(a);
      }
      case "newest":
      default:
        return itemTimestamp(b) - itemTimestamp(a) || a.filename.localeCompare(b.filename);
    }
  });
  return list;
}

function formatDayKey(ts: number): string {
  const d = new Date(ts);
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

export function buildGallerySections(
  items: OutputItem[],
  sort: GallerySort,
  groupBy: GalleryGroupBy,
  labels: GallerySectionLabels,
  nowMs: number = Date.now(),
): GallerySection[] {
  const sorted = sortGalleryItems(items, sort);
  if (sorted.length === 0) return [];

  if (groupBy === "none") {
    return [{ id: "all", label: "", kind: "flat", items: sorted }];
  }

  if (groupBy === "date") {
    const todayKey = formatDayKey(nowMs);
    const yesterdayKey = formatDayKey(nowMs - 86_400_000);
    const map = new Map<string, OutputItem[]>();
    for (const item of sorted) {
      const key = formatDayKey(itemTimestamp(item));
      const list = map.get(key);
      if (list) list.push(item);
      else map.set(key, [item]);
    }
    const keys = Array.from(map.keys()).sort((a, b) =>
      sort === "oldest" ? a.localeCompare(b) : b.localeCompare(a),
    );
    return keys.map((key) => ({
      id: `date:${key}`,
      label:
        key === todayKey
          ? labels.today
          : key === yesterdayKey
            ? labels.yesterday
            : key,
      kind: "date",
      items: map.get(key)!,
    }));
  }

  if (groupBy === "recipe") {
    const map = new Map<string, OutputItem[]>();
    for (const item of sorted) {
      const key = item.meta?.recipe?.trim() || "";
      const list = map.get(key);
      if (list) list.push(item);
      else map.set(key, [item]);
    }
    const keys = Array.from(map.keys()).sort((a, b) => {
      if (!a) return 1;
      if (!b) return -1;
      return a.localeCompare(b);
    });
    return keys.map((key) => ({
      id: `recipe:${key || "unknown"}`,
      label: key || labels.unknownRecipe,
      kind: "recipe",
      items: map.get(key)!,
    }));
  }

  // groupBy === "rating" (5 -> 1 -> unrated)
  const buckets = new Map<number, OutputItem[]>();
  for (const item of sorted) {
    const r = itemRating(item);
    const list = buckets.get(r);
    if (list) list.push(item);
    else buckets.set(r, [item]);
  }
  const order = [5, 4, 3, 2, 1, 0];
  return order
    .filter((r) => buckets.has(r))
    .map((r) => ({
      id: `rating:${r}`,
      label: r === 0 ? labels.unrated : labels.ratingLabel(r),
      kind: "rating",
      items: buckets.get(r)!,
    }));
}

export type GalleryDisplayEntry =
  | {
      kind: "batch";
      batchId: string;
      cover: OutputItem;
      items: OutputItem[];
    }
  | {
      kind: "batch_collapse";
      batchId: string;
      cover: OutputItem;
      items: OutputItem[];
    }
  | {
      kind: "item";
      item: OutputItem;
      expandedFromBatchId?: string;
      batchIndex?: number;
      batchSize?: number;
    };

/**
 * Merges multi-image batches inside a gallery section into collapsed stack cards,
 * dynamically expanding any batch whose id is present in `expandedBatchIds`
 * (placing a pseudo collapse card at the batch's original slot followed by each image).
 */
export function buildGalleryDisplayEntries(
  items: OutputItem[],
  expandedBatchIds: ReadonlySet<string>,
): GalleryDisplayEntry[] {
  const buckets = new Map<string, OutputItem[]>();
  for (const item of items) {
    const bid = item.meta?.batch?.id;
    if (!bid) continue;
    const list = buckets.get(bid);
    if (list) list.push(item);
    else buckets.set(bid, [item]);
  }

  const entries: GalleryDisplayEntry[] = [];
  const emitted = new Set<string>();

  for (const item of items) {
    const bid = item.meta?.batch?.id;
    const bucket = bid ? buckets.get(bid) : undefined;
    if (bid && bucket && bucket.length > 1) {
      if (emitted.has(bid)) continue;
      emitted.add(bid);
      const ordered = [...bucket].sort(
        (a, b) => (a.meta?.batch?.index ?? 0) - (b.meta?.batch?.index ?? 0),
      );
      if (expandedBatchIds.has(bid)) {
        entries.push({
          kind: "batch_collapse",
          batchId: bid,
          cover: ordered[0],
          items: ordered,
        });
        ordered.forEach((child, idx) => {
          entries.push({
            kind: "item",
            item: child,
            expandedFromBatchId: bid,
            batchIndex: idx,
            batchSize: ordered.length,
          });
        });
      } else {
        entries.push({
          kind: "batch",
          batchId: bid,
          cover: ordered[0],
          items: ordered,
        });
      }
    } else {
      entries.push({ kind: "item", item });
    }
  }

  return entries;
}
