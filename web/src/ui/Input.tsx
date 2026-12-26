import {
  forwardRef,
  useCallback,
  useEffect,
  useRef,
  type InputHTMLAttributes,
  type TextareaHTMLAttributes,
} from "react";
import { ScrollbarTracks, useOverlayScrollbar } from "./ScrollArea";
import styles from "./Input.module.scss";

export interface InputProps extends InputHTMLAttributes<HTMLInputElement> {
  mono?: boolean;
}

export const Input = forwardRef<HTMLInputElement, InputProps>(function Input(
  { mono = false, className = "", ...rest },
  ref,
) {
  return (
    <input
      ref={ref}
      className={[styles.control, styles.input, mono ? styles.mono : "", className]
        .filter(Boolean)
        .join(" ")}
      {...rest}
    />
  );
});

export interface TextareaProps extends TextareaHTMLAttributes<HTMLTextAreaElement> {
  mono?: boolean;
}

export const Textarea = forwardRef<HTMLTextAreaElement, TextareaProps>(function Textarea(
  { mono = false, className = "", onScroll, onInput, ...rest },
  ref,
) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const innerRef = useRef<HTMLTextAreaElement | null>(null);

  const setRefs = useCallback(
    (el: HTMLTextAreaElement | null) => {
      innerRef.current = el;
      if (typeof ref === "function") ref(el);
      else if (ref) ref.current = el;
    },
    [ref],
  );

  const controller = useOverlayScrollbar({
    rootRef: wrapRef,
    viewportRef: innerRef,
    orientation: "vertical",
    bottomInset: 10,
  });

  useEffect(() => {
    controller.sync();
  }, [controller.sync, rest.value, rest.defaultValue]);

  return (
    <div
      ref={wrapRef}
      className={styles.textareaWrap}
      onPointerMove={controller.onRootPointerMove}
    >
      <textarea
        ref={setRefs}
        className={[styles.control, styles.textarea, mono ? styles.mono : "", className]
          .filter(Boolean)
          .join(" ")}
        onScroll={(e) => {
          controller.onScroll();
          onScroll?.(e);
        }}
        onInput={(e) => {
          controller.sync();
          onInput?.(e);
        }}
        {...rest}
      />
      <ScrollbarTracks controller={controller} bottomInset={10} />
    </div>
  );
});
