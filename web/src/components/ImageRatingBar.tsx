import { useState, type MouseEvent } from "react";
import { useI18n } from "../i18n";
import { IconHeart, IconStar } from "../ui";
import styles from "./ImageRatingBar.module.scss";

export interface StarRatingProps {
  value: number;
  onChange: (next: number) => void;
  size?: "sm" | "md";
  stopPropagation?: boolean;
}

export function StarRating({
  value,
  onChange,
  size = "sm",
  stopPropagation = false,
}: StarRatingProps) {
  const { messages, fmt } = useI18n();
  const [hover, setHover] = useState(0);
  const iconSize = size === "md" ? 15 : 12;

  const handleClick = (e: MouseEvent, star: number) => {
    if (stopPropagation) e.stopPropagation();
    onChange(value === star ? 0 : star);
  };

  return (
    <div
      className={styles.stars}
      role="group"
      aria-label={messages.gallery.ratingLabel}
      title={value > 0 ? messages.gallery.clearRatingHint : messages.gallery.ratingLabel}
      onMouseLeave={() => setHover(0)}
    >
      {[1, 2, 3, 4, 5].map((star) => {
        const isFilled = hover > 0 ? star <= hover : star <= value;
        const isPreview = hover > 0 && star <= hover && star > value;
        return (
          <button
            key={star}
            type="button"
            className={[
              styles.starBtn,
              isFilled ? styles.starFilled : "",
              isPreview ? styles.starPreview : "",
            ]
              .filter(Boolean)
              .join(" ")}
            aria-label={fmt(messages.gallery.rateStarsAria, { stars: star })}
            aria-pressed={star <= value}
            onMouseEnter={() => setHover(star)}
            onClick={(e) => handleClick(e, star)}
          >
            <IconStar size={iconSize} filled={isFilled} />
          </button>
        );
      })}
    </div>
  );
}

export interface FavoriteButtonProps {
  active: boolean;
  onToggle: () => void;
  size?: "sm" | "md";
  overlay?: boolean;
  stopPropagation?: boolean;
  className?: string;
}

export function FavoriteButton({
  active,
  onToggle,
  size = "md",
  overlay = false,
  stopPropagation = false,
  className = "",
}: FavoriteButtonProps) {
  const { messages } = useI18n();
  const label = active ? messages.gallery.unfavorite : messages.gallery.favorite;
  return (
    <button
      type="button"
      className={[
        styles.favBtn,
        overlay ? styles.favOverlay : "",
        active ? styles.favActive : "",
        className,
      ]
        .filter(Boolean)
        .join(" ")}
      title={label}
      aria-label={label}
      aria-pressed={active}
      onClick={(e) => {
        if (stopPropagation) e.stopPropagation();
        onToggle();
      }}
    >
      <IconHeart size={size === "md" ? 14 : 13} filled={active} />
    </button>
  );
}
