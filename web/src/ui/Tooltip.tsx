import { useRef, useState } from "react";
import { createPortal } from "react-dom";
import { IconHelp } from "./Icons";
import { useAnimatedPresence } from "./useAnimatedPresence";
import styles from "./Tooltip.module.scss";

export function HelpTip({ text }: { text: string }) {
  const [open, setOpen] = useState(false);
  const { mounted, state } = useAnimatedPresence(open, 130);
  const [pos, setPos] = useState<{
    top?: number;
    bottom?: number;
    left: number;
    side: "top" | "bottom";
  }>({ top: 0, left: 0, side: "top" });
  const btnRef = useRef<HTMLButtonElement>(null);

  const show = () => {
    const el = btnRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const left = Math.max(8, Math.min(rect.left - 80, window.innerWidth - 252));
    const placeTop = rect.top > 72;
    if (placeTop) {
      setPos({ bottom: window.innerHeight - rect.top + 8, left, side: "top" });
    } else {
      setPos({ top: rect.bottom + 8, left, side: "bottom" });
    }
    setOpen(true);
  };

  return (
    <>
      <button
        ref={btnRef}
        type="button"
        className={styles.helpBtn}
        aria-label={text}
        onMouseEnter={show}
        onMouseLeave={() => setOpen(false)}
        onFocus={show}
        onBlur={() => setOpen(false)}
      >
        <IconHelp size={13} />
      </button>
      {mounted &&
        createPortal(
          <div
            role="tooltip"
            data-side={pos.side}
            data-state={state}
            className={styles.tip}
            style={{ top: pos.top, bottom: pos.bottom, left: pos.left }}
          >
            {text}
          </div>,
          document.body,
        )}
    </>
  );
}
