import { useMemo, useState } from "react";
import type { RecipeEntry } from "../../client";
import { useI18n } from "../../i18n";
import { Input, ScrollArea, Tooltip } from "../../ui";
import styles from "../RecipeConfigModal.module.scss";

export interface RecipeBrowserProps {
  recipes: RecipeEntry[];
  selectedId: string;
  loadedRecipeId: string | null;
  onSelect: (id: string) => void;
}

export function RecipeBrowser({
  recipes,
  selectedId,
  loadedRecipeId,
  onSelect,
}: RecipeBrowserProps) {
  const { messages, recipeLabel } = useI18n();
  const [search, setSearch] = useState("");

  const groupedRecipes = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = q
      ? recipes.filter((r) => {
          const hay = `${r.id} ${r.family} ${r.label} ${recipeLabel(r)}`.toLowerCase();
          return hay.includes(q);
        })
      : recipes;

    const groups = new Map<string, RecipeEntry[]>();
    for (const r of filtered) {
      const fam = r.family || "other";
      const list = groups.get(fam) ?? [];
      list.push(r);
      groups.set(fam, list);
    }
    return Array.from(groups.entries());
  }, [recipes, search, recipeLabel]);

  return (
    <nav className={styles.sidebar} aria-label={messages.header.selectRecipe}>
      <div className={styles.searchWrap}>
        <Input
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder={messages.configModal.searchPlaceholder}
          aria-label={messages.configModal.searchPlaceholder}
        />
      </div>

      <ScrollArea className={styles.recipeList} contentClassName={styles.recipeListContent}>
        {groupedRecipes.length === 0 ? (
          <div className={styles.noMatches}>{messages.configModal.noMatches}</div>
        ) : (
          groupedRecipes.map(([family, items]) => (
            <div key={family} className={styles.familyGroup}>
              <span className={styles.familyLabel}>{family.replace(/_/g, " ")}</span>
              {items.map((r) => {
                const isActive = r.id === selectedId;
                const isLoaded = r.id === loadedRecipeId;
                return (
                  <button
                    key={r.id}
                    type="button"
                    className={`${styles.recipeItem} ${isActive ? styles.active : ""}`}
                    onClick={() => onSelect(r.id)}
                  >
                    <div className={styles.recipeItemTop}>
                      <span className={styles.recipeItemTitle}>{recipeLabel(r)}</span>
                      {isLoaded && (
                        <Tooltip content={messages.configModal.currentlyLoaded}>
                          <span className={styles.loadedDot} />
                        </Tooltip>
                      )}
                    </div>
                    <span className={styles.recipeItemId}>{r.id}</span>
                  </button>
                );
              })}
            </div>
          ))
        )}
      </ScrollArea>
    </nav>
  );
}
