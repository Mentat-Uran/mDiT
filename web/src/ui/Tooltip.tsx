import {
  cloneElement,
  isValidElement,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type FocusEvent,
  type MouseEvent,
  type PointerEvent,
  type ReactElement,
  type Ref,
} from "react";
import { createPortal } from "react-dom";
import { handleExitAnimationEnd } from "./floating";
import { IconHelp } from "./Icons";
import { useAnimatedPresence } from "./useAnimatedPresence";
import styles from "./Tooltip.module.scss";

export type TooltipSide = "auto" | "top" | "bottom";

interface TriggerChildProps {
  ref?: Ref<HTMLElement>;
  onMouseEnter?: (e: MouseEvent<HTMLElement>) => void;
  onMouseLeave?: (e: MouseEvent<HTMLElement>) => void;
  onFocus?: (e: FocusEvent<HTMLElement>) => void;
  onBlur?: (e: FocusEvent<HTMLElement>) => void;
  onPointerDown?: (e: PointerEvent<HTMLElement>) => void;
  onClick?: (e: MouseEvent<HTMLElement>) => void;
}

export interface TooltipProps {
  content?: string | null;
  side?: TooltipSide;
  delay?: number;
  children: ReactElement<TriggerChildProps>;
}

function assignRef<T>(ref: Ref<T> | undefined, value: T | null) {
  if (!ref) return;
  if (typeof ref === "function") {
    ref(value);
  } else {
    (ref as { current: T | null }).current = value;
  }
}

export function Tooltip({
  content,
  side = "auto",
  delay = 260,
  children,
}: TooltipProps) {
  const text = content?.trim() ?? "";
  const [open, setOpen] = useState(false);
  const { mounted, state, finishExit } = useAnimatedPresence(open && Boolean(text), 180);
  const [pos, setPos] = useState<{
    top: number;
    left: number;
    side: "top" | "bottom";
    theme?: string;
  }>({ top: -9999, left: -9999, side: "top" });

  const triggerRef = useRef<HTMLElement | null>(null);
  const tipRef = useRef<HTMLDivElement | null>(null);
  const timerRef = useRef<number | null>(null);

  const clearTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const hide = useCallback(() => {
    clearTimer();
    setOpen(false);
  }, [clearTimer]);

  const scheduleOpen = useCallback(
    (ms: number) => {
      if (!text) return;
      clearTimer();
      if (ms <= 0) {
        setOpen(true);
      } else {
        timerRef.current = window.setTimeout(() => {
          timerRef.current = null;
          setOpen(true);
        }, ms);
      }
    },
    [clearTimer, text],
  );

  useEffect(() => clearTimer, [clearTimer]);

  // Dismiss immediately if content disappears or viewport scrolls/resizes while open.
  useEffect(() => {
    if (!text) hide();
  }, [text, hide]);

  useEffect(() => {
    if (!open) return;
    const onDismiss = () => hide();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") hide();
    };
    window.addEventListener("scroll", onDismiss, true);
    window.addEventListener("resize", onDismiss);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("scroll", onDismiss, true);
      window.removeEventListener("resize", onDismiss);
      window.removeEventListener("keydown", onKey);
    };
  }, [open, hide]);

  useLayoutEffect(() => {
    if (!mounted || !open) return;
    const trigger = triggerRef.current;
    const tip = tipRef.current;
    if (!trigger || !tip) return;

    const tr = trigger.getBoundingClientRect();
    const tipW = tip.offsetWidth || Math.min(240, text.length * 7 + 18);
    const tipH = tip.offsetHeight || 28;
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    const left = Math.max(8, Math.min(tr.left + tr.width / 2 - tipW / 2, vw - tipW - 8));
    const preferBottom =
      side === "bottom" || (side === "auto" && tr.top < tipH + 14);
    const resolvedSide: "top" | "bottom" =
      preferBottom && tr.bottom + tipH + 14 <= vh ? "bottom" : preferBottom ? "bottom" : "top";
    const top =
      resolvedSide === "bottom"
        ? Math.min(vh - tipH - 8, tr.bottom + 8)
        : Math.max(8, tr.top - tipH - 8);
    const theme = trigger.closest("[data-theme]")?.getAttribute("data-theme") ?? undefined;

    setPos({ top, left, side: resolvedSide, theme });
  }, [mounted, open, side, text]);

  if (!text || !isValidElement(children)) {
    return children;
  }

  const childProps = children.props;
  const childRef = childProps.ref;

  const mergedTrigger = cloneElement(children, {
    ref: (node: HTMLElement | null) => {
      triggerRef.current = node;
      assignRef(childRef, node);
    },
    onMouseEnter: (e: MouseEvent<HTMLElement>) => {
      childProps.onMouseEnter?.(e);
      scheduleOpen(delay);
    },
    onMouseLeave: (e: MouseEvent<HTMLElement>) => {
      childProps.onMouseLeave?.(e);
      hide();
    },
    onFocus: (e: FocusEvent<HTMLElement>) => {
      childProps.onFocus?.(e);
      // Only open on keyboard focus (:focus-visible) so mouse clicks never leave a stuck tooltip.
      let keyboardFocus = true;
      try {
        keyboardFocus = e.currentTarget.matches(":focus-visible");
      } catch {
        keyboardFocus = false;
      }
      if (keyboardFocus) scheduleOpen(0);
    },
    onBlur: (e: FocusEvent<HTMLElement>) => {
      childProps.onBlur?.(e);
      hide();
    },
    onPointerDown: (e: PointerEvent<HTMLElement>) => {
      childProps.onPointerDown?.(e);
      hide();
    },
    onClick: (e: MouseEvent<HTMLElement>) => {
      childProps.onClick?.(e);
      hide();
    },
  });

  return (
    <>
      {mergedTrigger}
      {mounted &&
        createPortal(
          <div
            ref={tipRef}
            role="tooltip"
            data-theme={pos.theme}
            data-side={pos.side}
            data-state={state}
            className={styles.tip}
            style={{ top: pos.top, left: pos.left }}
            onAnimationEnd={(e) => handleExitAnimationEnd(e, open, finishExit)}
          >
            {text}
          </div>,
          document.body,
        )}
    </>
  );
}

export function HelpTip({ text }: { text: string }) {
  return (
    <Tooltip content={text} delay={80}>
      <button type="button" className={styles.helpBtn} aria-label={text}>
        <IconHelp size={13} />
      </button>
    </Tooltip>
  );
}
