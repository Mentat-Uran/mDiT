import { useCallback, useEffect, useState } from "react";

export type PresenceState = "open" | "closed";

export interface AnimatedPresence {
  mounted: boolean;
  state: PresenceState;
  /** Call from the exiting element's `onAnimationEnd` to unmount on the exact completion frame. */
  finishExit: () => void;
}

/**
 * Keeps an overlay, modal, popover, or drawer mounted during its exit
 * animation while immediately exposing `state: "open" | "closed"` for CSS
 * `data-state` symmetric enter/exit transitions.
 */
export function useAnimatedPresence(open: boolean, exitMs = 240): AnimatedPresence {
  const [stayingMounted, setStayingMounted] = useState(open);

  // Latch synchronously during render so an immediate close before passive effects
  // flush never skips the exit animation.
  if (open && !stayingMounted) {
    setStayingMounted(true);
  }

  const finishExit = useCallback(() => {
    if (!open) setStayingMounted(false);
  }, [open]);

  useEffect(() => {
    if (open || !stayingMounted) return;
    const id = window.setTimeout(() => setStayingMounted(false), exitMs);
    return () => window.clearTimeout(id);
  }, [open, exitMs, stayingMounted]);

  return {
    mounted: open || stayingMounted,
    state: open ? "open" : "closed",
    finishExit,
  };
}
