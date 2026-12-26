import { useCallback, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import {
  computeFloatingPos,
  handleExitAnimationEnd,
  useFloatingDismiss,
  type FloatingPos,
} from "./floating";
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
  const { mounted, state, finishExit } = useAnimatedPresence(open, 220);
  const [pos, setPos] = useState<FloatingPos>({ top: 0, left: 0, side: "bottom" });
  const wrapRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const updatePos = useCallback(() => {
    const el = wrapRef.current;
    if (!el) return;
    const menuW = menuRef.current?.offsetWidth || 200;
    const menuH = menuRef.current?.offsetHeight || 220;
    setPos(computeFloatingPos(el.getBoundingClientRect(), menuW, menuH, { align, gap: 6 }));
  }, [align]);

  useLayoutEffect(() => {
    if (open) updatePos();
  }, [open, entries.length, updatePos]);

  const close = useCallback(() => setOpen(false), []);
  useFloatingDismiss(open, [wrapRef, menuRef], close, updatePos);

  return (
    <div ref={wrapRef} className={styles.anchor}>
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
            onAnimationEnd={(e) => handleExitAnimationEnd(e, open, finishExit)}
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
