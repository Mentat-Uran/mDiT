import { forwardRef, type ButtonHTMLAttributes } from "react";
import { Tooltip, type TooltipSide } from "./Tooltip";
import styles from "./Button.module.scss";

export type ButtonVariant =
  | "primary"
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
  /** Custom themed tooltip text (also intercepts `title` so native OS tooltips never appear). */
  tooltip?: string;
  tooltipSide?: TooltipSide;
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(function Button(
  {
    variant = "secondary",
    size = "sm",
    iconOnly = false,
    active = false,
    fullWidth = false,
    tooltip,
    tooltipSide = "auto",
    title,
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

  const tipText = tooltip ?? title;
  const buttonEl = <button ref={ref} type={type} className={cls} {...rest} />;

  return tipText ? (
    <Tooltip content={tipText} side={tooltipSide}>
      {buttonEl}
    </Tooltip>
  ) : (
    buttonEl
  );
});
