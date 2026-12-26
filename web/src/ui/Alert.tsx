import type { ReactNode } from "react";
import { IconClose } from "./Icons";
import { ScrollArea } from "./ScrollArea";
import { Tooltip } from "./Tooltip";
import styles from "./Alert.module.scss";

export type AlertTone = "error" | "warn" | "success" | "info";

export interface AlertProps {
  tone: AlertTone;
  title?: string;
  action?: ReactNode;
  onDismiss?: () => void;
  dismissLabel?: string;
  scrollable?: boolean;
  inline?: boolean;
  children: ReactNode;
}

export function Alert({
  tone,
  title,
  action,
  onDismiss,
  dismissLabel = "Close",
  scrollable = false,
  inline = false,
  children,
}: AlertProps) {
  const showHead = Boolean(title || action || onDismiss);
  const body = scrollable ? (
    <ScrollArea className={styles.scroll}>{children}</ScrollArea>
  ) : (
    children
  );

  return (
    <div
      className={`${styles.alert} ${styles[tone]} ${inline ? styles.inline : ""}`}
      role={tone === "error" ? "alert" : "status"}
    >
      {showHead && !inline && (
        <div className={styles.head}>
          {title && <strong className={styles.title}>{title}</strong>}
          <div className={styles.headEnd}>
            {action}
            {onDismiss && (
              <Tooltip content={dismissLabel}>
                <button
                  type="button"
                  className={styles.dismissBtn}
                  onClick={onDismiss}
                  aria-label={dismissLabel}
                >
                  <IconClose size={12} />
                </button>
              </Tooltip>
            )}
          </div>
        </div>
      )}
      <div className={styles.body}>{body}</div>
      {inline && (action || onDismiss) && (
        <div className={styles.headEnd}>
          {action}
          {onDismiss && (
            <Tooltip content={dismissLabel}>
              <button
                type="button"
                className={styles.dismissBtn}
                onClick={onDismiss}
                aria-label={dismissLabel}
              >
                <IconClose size={12} />
              </button>
            </Tooltip>
          )}
        </div>
      )}
    </div>
  );
}
