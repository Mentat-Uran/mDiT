import type { ReactNode } from "react";
import styles from "./Badge.module.scss";

export type BadgeTone = "neutral" | "accent" | "ok" | "warn" | "danger";

export interface BadgeProps {
  tone?: BadgeTone;
  mono?: boolean;
  className?: string;
  children: ReactNode;
}

export function Badge({
  tone = "neutral",
  mono = false,
  className = "",
  children,
}: BadgeProps) {
  return (
    <span
      className={[styles.badge, styles[tone], mono ? styles.mono : "", className]
        .filter(Boolean)
        .join(" ")}
    >
      {children}
    </span>
  );
}
