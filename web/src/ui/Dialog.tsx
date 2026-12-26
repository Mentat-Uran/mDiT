import { useEffect, type DragEvent, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { Button } from "./Button";
import { handleExitAnimationEnd } from "./floating";
import { IconClose } from "./Icons";
import { ScrollArea } from "./ScrollArea";
import { useAnimatedPresence } from "./useAnimatedPresence";
import styles from "./Dialog.module.scss";

export interface DialogProps {
  open: boolean;
  title: string;
  subtitle?: string;
  ariaLabel?: string;
  size?: "md" | "lg";
  flushBody?: boolean;
  onClose: () => void;
  closeLabel?: string;
  footer?: ReactNode;
  children: ReactNode;
  onDragOver?: (e: DragEvent<HTMLDivElement>) => void;
  onDragLeave?: (e: DragEvent<HTMLDivElement>) => void;
  onDrop?: (e: DragEvent<HTMLDivElement>) => void;
}

export function Dialog({
  open,
  title,
  subtitle,
  ariaLabel,
  size = "md",
  flushBody = false,
  onClose,
  closeLabel = "Close",
  footer,
  children,
  onDragOver,
  onDragLeave,
  onDrop,
}: DialogProps) {
  const { mounted, state, finishExit } = useAnimatedPresence(open, 320);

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
      aria-label={ariaLabel || title}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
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
        className={`${styles.card} ${size === "lg" ? styles.lg : ""}`}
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
        {flushBody ? (
          <div className={styles.bodyFlush}>{children}</div>
        ) : (
          <ScrollArea className={styles.body} contentClassName={styles.bodyContent}>
            {children}
          </ScrollArea>
        )}
        {footer && <div className={styles.foot}>{footer}</div>}
      </div>
    </div>,
    document.body,
  );
}
