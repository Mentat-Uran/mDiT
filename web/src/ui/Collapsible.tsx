import type { ReactNode } from "react";
import { Collapse } from "./Collapse";
import { IconChevronDown } from "./Icons";
import styles from "./Collapsible.module.scss";

export interface CollapsibleProps {
  open: boolean;
  onToggle: () => void;
  title: string;
  icon?: ReactNode;
  badge?: string | number;
  children: ReactNode;
}

export function Collapsible({
  open,
  onToggle,
  title,
  icon,
  badge,
  children,
}: CollapsibleProps) {
  return (
    <section className={`${styles.root} ${open ? styles.open : ""}`}>
      <button
        type="button"
        className={styles.trigger}
        onClick={onToggle}
        aria-expanded={open}
      >
        <span className={styles.left}>
          {icon}
          <span>{title}</span>
          {badge !== undefined && <span className={styles.meta}>{badge}</span>}
        </span>
        <IconChevronDown size={14} className={styles.chevron} />
      </button>
      <Collapse open={open}>
        <div className={styles.content}>{children}</div>
      </Collapse>
    </section>
  );
}
