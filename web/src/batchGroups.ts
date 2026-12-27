import type { OutputItem } from "./client";

export interface OutputGroup {
  /** Stable key: `batch.id` when grouped, otherwise `cover.filename`. */
  id: string;
  /** True when this group contains 2 or more images from the same batch. */
  isBatch: boolean;
  /** Shared batch identifier from embedded metadata, if present. */
  batchId: string | null;
  /** Images belonging to this group, ordered by `batch.index` ascending. */
  items: OutputItem[];
  /** Representative cover image (`items[0]`). */
  cover: OutputItem;
  /** Most recent modification timestamp across items in the group. */
  modified_ms: number;
}

/**
 * Group flat output items (ordered newest-first by backend) into batch cards
 * and standalone images.
 *
 * - Images sharing a non-empty `meta.batch.id` are grouped together and ordered
 *   by `meta.batch.index` ascending (0, 1, 2, ...).
 * - Groups themselves stay ordered newest-first by their latest `modified_ms`.
 * - A batch reduced to a single remaining image behaves as a standalone item.
 */
export function groupOutputsIntoBatches(items: OutputItem[]): OutputGroup[] {
  const byBatchId = new Map<string, OutputItem[]>();
  const order: Array<{ kind: "batch"; batchId: string } | { kind: "single"; item: OutputItem }> = [];

  for (const item of items) {
    const bid = item.meta?.batch?.id?.trim();
    if (bid) {
      const bucket = byBatchId.get(bid);
      if (bucket) {
        bucket.push(item);
      } else {
        byBatchId.set(bid, [item]);
        order.push({ kind: "batch", batchId: bid });
      }
    } else {
      order.push({ kind: "single", item });
    }
  }

  const groups: OutputGroup[] = [];
  for (const entry of order) {
    if (entry.kind === "single") {
      groups.push({
        id: entry.item.filename,
        isBatch: false,
        batchId: null,
        items: [entry.item],
        cover: entry.item,
        modified_ms: entry.item.modified_ms,
      });
    } else {
      const members = byBatchId.get(entry.batchId) ?? [];
      if (members.length === 0) continue;
      members.sort((a, b) => {
        const ai = a.meta?.batch?.index ?? Number.MAX_SAFE_INTEGER;
        const bi = b.meta?.batch?.index ?? Number.MAX_SAFE_INTEGER;
        if (ai !== bi) return ai - bi;
        return a.filename.localeCompare(b.filename);
      });
      let newestMs = 0;
      for (const m of members) {
        if (m.modified_ms > newestMs) newestMs = m.modified_ms;
      }
      const isBatch = members.length > 1;
      groups.push({
        id: isBatch ? entry.batchId : members[0].filename,
        isBatch,
        batchId: entry.batchId,
        items: members,
        cover: members[0],
        modified_ms: newestMs,
      });
    }
  }

  return groups;
}

/**
 * Flatten grouped batches into a single navigation sequence where traversing
 * left/right steps through every image inside the current batch first before
 * advancing to the adjacent batch or standalone image.
 */
export function flattenBatchNavOrder(groups: OutputGroup[]): OutputItem[] {
  const flat: OutputItem[] = [];
  for (const group of groups) {
    for (const item of group.items) {
      flat.push(item);
    }
  }
  return flat;
}

export function findGroupForFilename(
  groups: OutputGroup[],
  filename: string | null | undefined,
): OutputGroup | null {
  if (!filename) return null;
  for (const g of groups) {
    if (g.items.some((it) => it.filename === filename)) return g;
  }
  return null;
}
