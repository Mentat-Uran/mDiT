import type { ReactNode } from "react";
import styles from "./DockPanel.module.scss";

export interface DockPanelProps {
  side: "left" | "right";
  open: boolean;
  width: number;
  disableTransition?: boolean;
  className?: string;
  innerClassName?: string;
  ariaLabel?: string;
  children: ReactNode;
}

export function DockPanel({
  side,
  open,
  width,
  disableTransition = false,
  className = "",
  innerClassName = "",
  ariaLabel,
  children,
}: DockPanelProps) {
  return (
    <aside
      aria-label={ariaLabel}
      aria-hidden={!open}
      data-dock-side={side}
      data-state={open ? "open" : "closed"}
      className={[
        styles.dock,
        side === "left" ? styles.left : styles.right,
        open ? styles.open : styles.closed,
        disableTransition ? styles.instant : "",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      style={{ width: open ? width : 0 }}
    >
      <div
        className={[styles.inner, innerClassName].filter(Boolean).join(" ")}
        style={{ width }}
      >
        {children}
      </div>
    </aside>
  );
}
