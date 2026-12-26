import type { ReactNode } from "react";
import styles from "./Collapse.module.scss";

export interface CollapseProps {
  open: boolean;
  className?: string;
  innerClassName?: string;
  children: ReactNode;
}

export function Collapse({
  open,
  className = "",
  innerClassName = "",
  children,
}: CollapseProps) {
  return (
    <div
      className={[styles.root, open ? styles.open : "", className]
        .filter(Boolean)
        .join(" ")}
      aria-hidden={!open}
    >
      <div className={[styles.inner, innerClassName].filter(Boolean).join(" ")}>
        {children}
      </div>
    </div>
  );
}
