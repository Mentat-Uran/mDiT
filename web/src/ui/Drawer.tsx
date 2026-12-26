import { useEffect, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { Button } from "./Button";
import { handleExitAnimationEnd } from "./floating";
import { IconClose } from "./Icons";
import { ScrollArea } from "./ScrollArea";
import { useAnimatedPresence } from "./useAnimatedPresence";
import styles from "./Drawer.module.scss";

export interface DrawerProps {
  open: boolean;
  title: string;
  subtitle?: string;
  closeLabel?: string;
  onClose: () => void;
  children: ReactNode;
}

export function Drawer({
  open,
  title,
  subtitle,
  closeLabel = "Close",
  onClose,
  children,
}: DrawerProps) {
  const { mounted, state, finishExit } = useAnimatedPresence(open, 340);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!mounted) return null;

  return createPortal(
    <div
      className={styles.root}
      data-state={state}
      role="dialog"
      aria-modal="true"
      aria-label={title}
    >
      <div
        className={styles.backdrop}
        data-state={state}
        aria-hidden="true"
        onMouseDown={() => {
          if (open) onClose();
        }}
      />
      <div
        className={styles.panel}
        data-state={state}
        onAnimationEnd={(e) => handleExitAnimationEnd(e, open, finishExit)}
      >
        <div className={styles.head}>
          <div className={styles.titleGroup}>
            <h2 className={styles.title}>{title}</h2>
            {subtitle && <p className={styles.subtitle}>{subtitle}</p>}
          </div>
          <Button
            variant="ghost"
            size="sm"
            iconOnly
            onClick={onClose}
            aria-label={closeLabel}
            title={closeLabel}
          >
            <IconClose size={15} />
          </Button>
        </div>
        <ScrollArea className={styles.body} contentClassName={styles.bodyContent}>
          {children}
        </ScrollArea>
      </div>
    </div>,
    document.body,
  );
}
