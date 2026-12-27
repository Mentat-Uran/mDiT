import { describe, expect, it } from "vitest";
import type { OutputItem } from "../client";
import {
  buildGalleryDisplayEntries,
  buildGallerySections,
  filterGalleryItems,
  sortGalleryItems,
  type GallerySectionLabels,
} from "../galleryView";

const LABELS: GallerySectionLabels = {
  today: "Today",
  yesterday: "Yesterday",
  unknownRecipe: "Unknown recipe",
  unrated: "Unrated",
  ratingLabel: (s) => `${s} Stars`,
};

function makeItem(overrides: Partial<OutputItem> & { filename: string }): OutputItem {
  return {
    url: `/v1/outputs/${overrides.filename}`,
    mime_type: "image/png",
    size_bytes: 1000,
    width: 1024,
    height: 1024,
    modified_ms: 1_700_000_000_000,
    favorite: false,
    rating: 0,
    meta: null,
    ...overrides,
  };
}

describe("galleryView", () => {
  const items: OutputItem[] = [
    makeItem({
      filename: "b_0.png",
      modified_ms: 1_700_000_200_000,
      width: 2048,
      height: 1024,
      favorite: true,
      rating: 5,
      meta: {
        recipe: "krea2/t2i",
        params: { prompt: "sunset mountain observatory" },
        batch: { id: "batchA", index: 0, size: 2 },
      },
    }),
    makeItem({
      filename: "b_1.png",
      modified_ms: 1_700_000_200_000,
      width: 2048,
      height: 1024,
      favorite: false,
      rating: 3,
      meta: {
        recipe: "krea2/t2i",
        params: { prompt: "sunset mountain observatory" },
        batch: { id: "batchA", index: 1, size: 2 },
      },
    }),
    makeItem({
      filename: "a_single.png",
      modified_ms: 1_700_000_100_000,
      width: 1024,
      height: 1024,
      favorite: true,
      rating: 4,
      meta: {
        recipe: "moss_image/t2i",
        params: { prompt: "neon ramen shop" },
      },
    }),
  ];

  it("filters by favorites, minimum rating, and search query", () => {
    expect(
      filterGalleryItems(items, { favoritesOnly: true, minRating: 0, query: "" }).map(
        (x) => x.filename,
      ),
    ).toEqual(["b_0.png", "a_single.png"]);

    expect(
      filterGalleryItems(items, { favoritesOnly: false, minRating: 4, query: "" }).map(
        (x) => x.filename,
      ),
    ).toEqual(["b_0.png", "a_single.png"]);

    expect(
      filterGalleryItems(items, { favoritesOnly: false, minRating: 0, query: "ramen" }).map(
        (x) => x.filename,
      ),
    ).toEqual(["a_single.png"]);
  });

  it("sorts by newest, oldest, rating_desc, name_asc, and resolution_desc", () => {
    expect(sortGalleryItems(items, "oldest").map((x) => x.filename)).toEqual([
      "a_single.png",
      "b_0.png",
      "b_1.png",
    ]);
    expect(sortGalleryItems(items, "rating_desc").map((x) => x.filename)).toEqual([
      "b_0.png",
      "a_single.png",
      "b_1.png",
    ]);
    expect(sortGalleryItems(items, "name_asc").map((x) => x.filename)).toEqual([
      "a_single.png",
      "b_0.png",
      "b_1.png",
    ]);
    expect(sortGalleryItems(items, "resolution_desc")[0].filename).toBe("b_0.png");
  });

  it("groups cleanly by date, recipe, and rating", () => {
    const todayMs = 1_700_000_200_000;
    const byDate = buildGallerySections(
      [
        items[0],
        makeItem({ filename: "prev_day.png", modified_ms: todayMs - 86_400_000 }),
      ],
      "newest",
      "date",
      LABELS,
      todayMs,
    );
    expect(byDate.map((s) => s.label)).toEqual(["Today", "Yesterday"]);
    expect(byDate[0].items.map((x) => x.filename)).toEqual(["b_0.png"]);

    const byRecipe = buildGallerySections(items, "newest", "recipe", LABELS);
    expect(byRecipe.map((s) => s.label)).toEqual(["krea2/t2i", "moss_image/t2i"]);

    const byRating = buildGallerySections(items, "newest", "rating", LABELS);
    expect(byRating.map((s) => s.label)).toEqual(["5 Stars", "4 Stars", "3 Stars"]);
  });

  it("merges multi-image batches into stack entries and expands them dynamically on demand", () => {
    const collapsed = buildGalleryDisplayEntries(items, new Set());
    expect(collapsed).toHaveLength(2);
    expect(collapsed[0]).toMatchObject({
      kind: "batch",
      batchId: "batchA",
    });
    if (collapsed[0].kind === "batch") {
      expect(collapsed[0].items.map((x) => x.filename)).toEqual(["b_0.png", "b_1.png"]);
    }
    expect(collapsed[1]).toMatchObject({ kind: "item" });

    const expanded = buildGalleryDisplayEntries(items, new Set(["batchA"]));
    expect(expanded).toHaveLength(4);
    expect(expanded[0]).toMatchObject({
      kind: "batch_collapse",
      batchId: "batchA",
    });
    expect(expanded[1]).toMatchObject({
      kind: "item",
      expandedFromBatchId: "batchA",
      batchIndex: 0,
      batchSize: 2,
    });
    expect(expanded[2]).toMatchObject({
      kind: "item",
      expandedFromBatchId: "batchA",
      batchIndex: 1,
      batchSize: 2,
    });
    expect(expanded[3]).toMatchObject({ kind: "item" });
  });
});
