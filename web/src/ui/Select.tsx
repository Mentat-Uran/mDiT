import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { handleExitAnimationEnd } from "./floating";
import { IconCheck, IconChevronDown } from "./Icons";
import { ScrollArea } from "./ScrollArea";
import { Tooltip } from "./Tooltip";
import { useAnimatedPresence } from "./useAnimatedPresence";
import styles from "./Select.module.scss";

export interface SelectOptionItem {
  value: string;
  label: string;
  subtitle?: string;
  badge?: string;
}

export interface SelectProps {
  id?: string;
  value: string;
  options: SelectOptionItem[];
  placeholder?: string;
  disabled?: boolean;
  mono?: boolean;
  compact?: boolean;
  ariaLabel?: string;
  className?: string;
  onChange: (value: string) => void;
}

export function Select({
  id,
  value,
  options,
  placeholder = "",
  disabled = false,
  mono = false,
  compact = false,
  ariaLabel,
  className = "",
  onChange,
}: SelectProps) {
  const [open, setOpen] = useState(false);
  const { mounted, state, finishExit } = useAnimatedPresence(open, 220);
  const [focusIdx, setFocusIdx] = useState(0);
  const [pos, setPos] = useState<{
    top: number;
    left: number;
    width: number;
    side: "bottom" | "top";
  }>({
    top: 0,
    left: 0,
    width: 220,
    side: "bottom",
  });

  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const selectedOpt = options.find((o) => o.value === value);

  const updatePos = () => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const width = Math.max(rect.width, 180);
    const spaceBelow = window.innerHeight - rect.bottom;
    const estHeight =
      menuRef.current?.offsetHeight || Math.min(280, options.length * 36 + 12);
    const flipTop = spaceBelow < estHeight + 8 && rect.top > estHeight + 8;
    const top = flipTop ? Math.max(8, rect.top - estHeight - 5) : rect.bottom + 5;
    const left = Math.min(rect.left, Math.max(8, window.innerWidth - width - 8));
    setPos({ top, left, width, side: flipTop ? "top" : "bottom" });
  };

  useLayoutEffect(() => {
    if (!open) return;
    updatePos();
    const idx = Math.max(
      0,
      options.findIndex((o) => o.value === value),
    );
    setFocusIdx(idx);
  }, [open, options.length, value]);

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (
        triggerRef.current?.contains(target) ||
        menuRef.current?.contains(target)
      ) {
        return;
      }
      setOpen(false);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        triggerRef.current?.focus();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setFocusIdx((i) => (options.length ? (i + 1) % options.length : 0));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setFocusIdx((i) =>
          options.length ? (i - 1 + options.length) % options.length : 0,
        );
      } else if (e.key === "Enter" && options[focusIdx]) {
        e.preventDefault();
        onChange(options[focusIdx].value);
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    const onRelayout = (e?: Event) => {
      if (
        e?.type === "scroll" &&
        e.target instanceof Node &&
        menuRef.current?.contains(e.target)
      ) {
        return;
      }
      updatePos();
    };
    document.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", onRelayout);
    window.addEventListener("scroll", onRelayout, true);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", onRelayout);
      window.removeEventListener("scroll", onRelayout, true);
    };
  }, [open, focusIdx, options, onChange]);

  return (
    <>
      <button
        ref={triggerRef}
        id={id}
        type="button"
        role="combobox"
        aria-expanded={open}
        aria-haspopup="listbox"
        aria-label={ariaLabel}
        disabled={disabled}
        className={[
          styles.trigger,
          compact ? styles.compact : "",
          open ? styles.open : "",
          className,
        ]
          .filter(Boolean)
          .join(" ")}
        onClick={() => setOpen((v) => !v)}
      >
        <span
          className={[
            styles.valueText,
            mono ? styles.mono : "",
            !selectedOpt ? styles.placeholder : "",
          ]
            .filter(Boolean)
            .join(" ")}
        >
          {selectedOpt ? selectedOpt.label : placeholder}
        </span>
        <IconChevronDown size={14} className={styles.chevron} />
      </button>

      {mounted &&
        createPortal(
          <div
            ref={menuRef}
            role="listbox"
            data-side={pos.side}
            data-state={state}
            className={styles.menu}
            style={{
              top: pos.top,
              left: pos.left,
              minWidth: pos.width,
              maxWidth: Math.max(pos.width, 340),
            }}
            onAnimationEnd={(e) => handleExitAnimationEnd(e, open, finishExit)}
          >
            <ScrollArea className={styles.menuScroll} contentClassName={styles.menuList}>
              {options.map((opt, idx) => {
                const isSelected = opt.value === value;
                return (
                  <button
                    key={`${opt.value}-${idx}`}
                    type="button"
                    role="option"
                    aria-selected={isSelected}
                    className={[
                      styles.option,
                      isSelected ? styles.selected : "",
                      idx === focusIdx ? styles.focused : "",
                    ]
                      .filter(Boolean)
                      .join(" ")}
                    onMouseEnter={() => setFocusIdx(idx)}
                    onClick={() => {
                      onChange(opt.value);
                      setOpen(false);
                      triggerRef.current?.focus();
                    }}
                  >
                    <div className={styles.optionMain}>
                      <Tooltip content={opt.label}>
                        <span className={`${styles.optionLabel} ${mono ? styles.mono : ""}`}>
                          {opt.label}
                        </span>
                      </Tooltip>
                      {opt.subtitle && (
                        <span className={styles.optionSub}>{opt.subtitle}</span>
                      )}
                    </div>
                    {isSelected && <IconCheck size={14} className={styles.optionCheck} />}
                  </button>
                );
              })}
            </ScrollArea>
          </div>,
          document.body,
        )}
    </>
  );
}
