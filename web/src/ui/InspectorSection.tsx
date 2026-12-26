import type { ReactNode } from "react";
import { Tooltip } from "./Tooltip";
import styles from "./InspectorSection.module.scss";

export interface InspectorSectionProps {
  title: string;
  end?: ReactNode;
  children: ReactNode;
}

export function InspectorSection({ title, end, children }: InspectorSectionProps) {
  return (
    <div className={styles.section}>
      <div className={styles.head}>
        <span>{title}</span>
        {end}
      </div>
      {children}
    </div>
  );
}

export function KvGrid({ children }: { children: ReactNode }) {
  return <div className={styles.kvGrid}>{children}</div>;
}

export interface KvItemProps {
  label: string;
  value: string;
  tooltip?: string;
  full?: boolean;
}

export function KvItem({ label, value, tooltip, full = false }: KvItemProps) {
  const tip = tooltip ?? (value && value !== "-" ? value : undefined);
  return (
    <div className={`${styles.kv} ${full ? styles.kvFull : ""}`}>
      <span>{label}</span>
      <Tooltip content={tip}>
        <code>{value}</code>
      </Tooltip>
    </div>
  );
}

export interface LoraListItem {
  label: string;
  tooltip?: string;
  strength: number;
}

export function LoraList({
  items,
  emptyLabel,
}: {
  items: LoraListItem[];
  emptyLabel: string;
}) {
  if (items.length === 0) {
    return (
      <div className={styles.kv}>
        <code>{emptyLabel}</code>
      </div>
    );
  }
  return (
    <div className={styles.loraList}>
      {items.map((item, idx) => (
        <div key={`${item.label}-${idx}`} className={styles.loraRow}>
          <Tooltip content={item.tooltip ?? item.label}>
            <code>{item.label}</code>
          </Tooltip>
          <span>{Number(item.strength).toFixed(2)}</span>
        </div>
      ))}
    </div>
  );
}
