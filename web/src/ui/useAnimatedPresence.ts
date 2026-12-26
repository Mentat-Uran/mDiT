import { useEffect, useState } from "react";

export type PresenceState = "open" | "closed";

export interface AnimatedPresence {
  mounted: boolean;
  state: PresenceState;
}

/**
 * Keeps an overlay, modal, popover, or drawer mounted during its exit
 * animation while immediately exposing `state: "open" | "closed"` for CSS
 * `data-state` symmetric enter/exit transitions.
 */
export function useAnimatedPresence(open: boolean, exitMs = 200): AnimatedPresence {
  const [stayingMounted, setStayingMounted] = useState(open);

  useEffect(() => {
    if (open) {
      setStayingMounted(true);
      return;
    }
    if (!stayingMounted) return;
    const id = window.setTimeout(() => setStayingMounted(false), exitMs);
    return () => window.clearTimeout(id);
  }, [open, exitMs, stayingMounted]);

  return {
    mounted: open || stayingMounted,
    state: open ? "open" : "closed",
  };
}
