import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { IconCheck } from "./Icons";
import { useAnimatedPresence } from "./useAnimatedPresence";
import styles from "./DropdownMenu.module.scss";

export type MenuEntry =
  | { kind: "separator" }
  | { kind: "label"; text: string }
  | {
      kind: "item";
      id: string;
      label: string;
      icon?: ReactNode;
      shortcut?: string;
      checked?: boolean;
      danger?: boolean;
      disabled?: boolean;
      keepOpen?: boolean;
      onSelect: () => void;
    };

export interface DropdownMenuProps {
  trigger: (props: { open: boolean; onClick: () => void }) => ReactNode;
  entries: MenuEntry[];
  align?: "start" | "end";
}

export function DropdownMenu({ trigger, entries, align = "end" }: DropdownMenuProps) {
  const [open, setOpen] = useState(false);
  const { mounted, state } = useAnimatedPresence(open, 150);
  const [pos, setPos] = useState<{ top: number; left: number; side: "bottom" | "top" }>({
    top: 0,
    left: 0,
    side: "bottom",
  });
  const wrapRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const updatePos = () => {
    const el = wrapRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const menuW = menuRef.current?.offsetWidth || 200;
    const menuH = menuRef.current?.offsetHeight || 220;
    const left =
      align === "end"
        ? Math.max(8, Math.min(rect.right - menuW, window.innerWidth - menuW - 8))
        : Math.max(8, Math.min(rect.left, window.innerWidth - menuW - 8));
    const flipTop =
      window.innerHeight - rect.bottom < menuH + 12 && rect.top > menuH + 12;
    const top = flipTop ? rect.top - menuH - 6 : rect.bottom + 6;
    setPos({ top, left, side: flipTop ? "top" : "bottom" });
  };

  useLayoutEffect(() => {
    if (open) updatePos();
  }, [open, entries.length]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      const t = e.target as Node;
      if (wrapRef.current?.contains(t) || menuRef.current?.contains(t)) return;
      setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    window.addEventListener("resize", updatePos);
    return () => {
      document.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("resize", updatePos);
    };
  }, [open]);

  return (
    <div ref={wrapRef} style={{ display: "inline-flex" }}>
      {trigger({ open, onClick: () => setOpen((v) => !v) })}
      {mounted &&
        createPortal(
          <div
            ref={menuRef}
            role="menu"
            data-side={pos.side}
            data-state={state}
            className={styles.menu}
            style={{ top: pos.top, left: pos.left }}
          >
            {entries.map((entry, idx) => {
              if (entry.kind === "separator") {
                return <div key={`sep-${idx}`} className={styles.separator} />;
              }
              if (entry.kind === "label") {
                return (
                  <div key={`lbl-${idx}`} className={styles.sectionLabel}>
                    {entry.text}
                  </div>
                );
              }
              return (
                <button
                  key={entry.id}
                  type="button"
                  role="menuitem"
                  disabled={entry.disabled}
                  className={`${styles.item} ${entry.danger ? styles.danger : ""}`}
                  onClick={() => {
                    entry.onSelect();
                    if (!entry.keepOpen) setOpen(false);
                  }}
                >
                  {entry.icon && <span className={styles.itemIcon}>{entry.icon}</span>}
                  <span className={styles.itemLabel}>{entry.label}</span>
                  {entry.checked ? (
                    <span className={styles.itemEnd}>
                      <IconCheck size={13} />
                    </span>
                  ) : entry.shortcut ? (
                    <span className={styles.itemEnd}>{entry.shortcut}</span>
                  ) : null}
                </button>
              );
            })}
          </div>,
          document.body,
        )}
    </div>
  );
}
