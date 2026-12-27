import styles from "./Toast.module.scss";

export interface ToastMessage {
  id: number;
  kind: "info" | "success" | "error";
  text: string;
  closing?: boolean;
}

export function ToastStack({ items }: { items: ToastMessage[] }) {
  if (items.length === 0) return null;
  return (
    <div className={styles.stack} aria-live="polite">
      {items.map((t) => (
        <div
          key={t.id}
          data-state={t.closing ? "closed" : "open"}
          className={`${styles.item} ${styles[t.kind]}`}
        >
          <span className={styles.dot} aria-hidden="true" />
          <span className={styles.text}>{t.text}</span>
        </div>
      ))}
    </div>
  );
}
