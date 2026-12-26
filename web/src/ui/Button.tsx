import { forwardRef, type ButtonHTMLAttributes } from "react";
import styles from "./Button.module.scss";

export type ButtonVariant =
  | "primary"
  | "accent"
  | "secondary"
  | "ghost"
  | "danger"
  | "ghostDanger";
export type ButtonSize = "xs" | "sm" | "md" | "lg";

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  iconOnly?: boolean;
  active?: boolean;
  fullWidth?: boolean;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  {
    variant = "secondary",
    size = "sm",
    iconOnly = false,
    active = false,
    fullWidth = false,
    type = "button",
    className = "",
    ...rest
  },
  ref,
) {
  const cls = [
    styles.btn,
    styles[size],
    styles[variant],
    iconOnly ? styles.iconOnly : "",
    active && variant === "ghost" ? styles.ghostActive : "",
    fullWidth ? styles.fullWidth : "",
    className,
  ]
    .filter(Boolean)
    .join(" ");

  return <button ref={ref} type={type} className={cls} {...rest} />;
});
