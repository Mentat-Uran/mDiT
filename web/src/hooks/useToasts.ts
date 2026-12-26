import { useCallback, useRef, useState } from "react";
import type { ToastMessage } from "../ui";

export type PushToast = (kind: ToastMessage["kind"], text: string) => void;

export function useToasts() {
  const [toasts, setToasts] = useState<ToastMessage[]>([]);
  const seq = useRef(0);

  const pushToast: PushToast = useCallback((kind, text) => {
    const id = ++seq.current;
    const ttl = kind === "error" ? 6000 : 3400;
    setToasts((prev) => [...prev, { id, kind, text, closing: false }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.map((t) => (t.id === id ? { ...t, closing: true } : t)));
    }, ttl);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, ttl + 220);
  }, []);

  return { toasts, pushToast };
}
