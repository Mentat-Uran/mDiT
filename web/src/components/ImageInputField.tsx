import { useState } from "react";
import type { FieldSpec, OutputItem } from "../client";
import { isVideoOutput, resolveApiUrl } from "../client";
import { useI18n } from "../i18n";
import { Button, IconClose, IconImage, IconUpload, Popover, ScrollArea, Tooltip } from "../ui";
import { isExternalFileDrag, isInPageDrag } from "../requestValidation";
import styles from "./ImageInputField.module.scss";

type MediaKind = "image" | "video" | "audio";

function mediaKindForWidget(widget: FieldSpec["widget"]): MediaKind {
  if (widget === "video_list") return "video";
  if (widget === "audio_list") return "audio";
  return "image";
}

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(reader.error || new Error("Failed to read media file"));
    reader.readAsDataURL(file);
  });
}

function previewSrcForMediaSpec(spec: string, baseUrl: string, kind: MediaKind): string | null {
  const s = spec.trim();
  if (!s) return null;
  if (kind === "image" && s.startsWith("data:image/")) return s;
  if (kind === "video" && s.startsWith("data:video/")) return s;
  if (kind === "audio" && s.startsWith("data:audio/")) return s;
  if (s.startsWith("output:")) {
    const fname = s.slice("output:".length).trim();
    if (!fname) return null;
    return resolveApiUrl(baseUrl, `/v1/outputs/${encodeURIComponent(fname)}`);
  }
  return null;
}

function acceptForKind(kind: MediaKind): string {
  if (kind === "video") {
    return "video/mp4,video/webm,video/x-matroska,video/quicktime,.mp4,.mkv,.webm,.mov";
  }
  if (kind === "audio") {
    return "audio/wav,audio/mpeg,audio/flac,audio/ogg,audio/mp4,audio/aac,.wav,.mp3,.flac,.ogg,.m4a,.aac,.opus";
  }
  return "image/png,image/jpeg,image/webp";
}

function matchesFileKind(file: File, kind: MediaKind): boolean {
  if (kind === "video") {
    return file.type.startsWith("video/") || /\.(mp4|mkv|webm|mov)$/i.test(file.name);
  }
  if (kind === "audio") {
    return (
      file.type.startsWith("audio/") ||
      /\.(wav|mp3|flac|ogg|m4a|aac|opus)$/i.test(file.name)
    );
  }
  return file.type.startsWith("image/") || /\.(png|jpe?g|webp)$/i.test(file.name);
}

function alignTo16(v: number): number {
  return Math.max(256, Math.min(4096, Math.round(v / 16) * 16));
}

function probeImageDimensions(
  src: string,
): Promise<{ width: number; height: number } | null> {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
        resolve({ width: img.naturalWidth, height: img.naturalHeight });
      } else {
        resolve(null);
      }
    };
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

export interface ImageInputFieldProps {
  field: FieldSpec;
  recipeId: string;
  value: unknown;
  baseUrl: string;
  outputs: OutputItem[];
  onChange: (next: unknown) => void;
  onMatchDimensions?: (widthKey: string, heightKey: string, w: number, h: number) => void;
}

export function ImageInputField({
  field,
  recipeId,
  value,
  baseUrl,
  outputs,
  onChange,
  onMatchDimensions,
}: ImageInputFieldProps) {
  const { messages, fmt, fieldPlaceholder } = useI18n();
  const [dragOver, setDragOver] = useState(false);
  const [galleryOpen, setGalleryOpen] = useState(false);

  const mediaKind = mediaKindForWidget(field.widget);
  const isMulti =
    field.widget === "image_list" ||
    field.widget === "video_list" ||
    field.widget === "audio_list";
  const maxCount = isMulti ? Math.max(1, Number(field.max ?? 10)) : 1;
  const items: string[] = isMulti
    ? Array.isArray(value)
      ? value.filter((x): x is string => typeof x === "string" && x.trim().length > 0)
      : []
    : typeof value === "string" && value.trim().length > 0
      ? [value]
      : [];

  const commit = (next: string[]) => {
    if (isMulti) onChange(next.slice(0, maxCount));
    else onChange(next[0] ?? "");
  };

  const addFiles = async (fileList: FileList | File[]) => {
    const files = Array.from(fileList).filter((f) => matchesFileKind(f, mediaKind));
    if (files.length === 0) return;
    const urls = await Promise.all(files.map(readFileAsDataUrl));
    commit(isMulti ? [...items, ...urls] : [urls[0]]);
  };

  const applyImageSize = async (spec: string) => {
    if (mediaKind !== "image" || !field.width_key || !field.height_key || !onMatchDimensions) {
      return;
    }
    const src = previewSrcForMediaSpec(spec, baseUrl, "image");
    if (!src) return;
    const dims = await probeImageDimensions(src);
    if (dims) {
      onMatchDimensions(
        field.width_key,
        field.height_key,
        alignTo16(dims.width),
        alignTo16(dims.height),
      );
    }
  };

  const labelForSpec = (spec: string) => {
    const s = spec.trim();
    if (s.startsWith("data:image/")) return messages.composer.uploadedImage;
    if (s.startsWith("data:video/")) return messages.composer.uploadedVideo;
    if (s.startsWith("data:audio/")) return messages.composer.uploadedAudio;
    if (s.startsWith("output:")) return s.slice("output:".length);
    return s;
  };

  const tagForIndex = (idx: number) => {
    if (mediaKind === "video") return `V${idx + 1}`;
    if (mediaKind === "audio") return `A${idx + 1}`;
    return `#${idx}`;
  };

  const galleryOutputs =
    mediaKind === "audio"
      ? []
      : outputs.filter((o) => (mediaKind === "video" ? isVideoOutput(o) : !isVideoOutput(o)));

  const addMoreTemplate =
    mediaKind === "video"
      ? messages.composer.addReferenceVideo
      : mediaKind === "audio"
        ? messages.composer.addReferenceAudio
        : messages.composer.addReferenceImage;

  const canAddMore = !isMulti || items.length < maxCount;
  const dropText =
    items.length === 0
      ? fieldPlaceholder(recipeId, field) || messages.composer.dropImagePrompt
      : isMulti
        ? fmt(addMoreTemplate, { count: items.length, max: maxCount })
        : messages.composer.replaceImagePrompt;

  return (
    <div className={styles.wrap}>
      {items.length > 0 && (
        <div
          className={`${styles.grid} ${isMulti && mediaKind !== "audio" ? styles.gridMulti : ""}`}
        >
          {items.map((spec, idx) => {
            const src = previewSrcForMediaSpec(spec, baseUrl, mediaKind);
            return (
              <div key={`${idx}-${spec.slice(0, 20)}`} className={styles.card}>
                {mediaKind === "audio" ? (
                  <div className={styles.audioCard}>
                    <span className={styles.audioLabel}>{labelForSpec(spec)}</span>
                    {src && (
                      <audio controls preload="metadata" src={src} className={styles.audioPlayer} />
                    )}
                  </div>
                ) : mediaKind === "video" && src ? (
                  <video
                    src={src}
                    muted
                    playsInline
                    preload="metadata"
                    className={styles.thumb}
                  />
                ) : src ? (
                  <img
                    src={src}
                    alt={labelForSpec(spec)}
                    className={styles.thumb}
                    draggable={false}
                  />
                ) : (
                  <div className={styles.placeholder}>{labelForSpec(spec)}</div>
                )}
                {isMulti && <span className={styles.refTag}>{tagForIndex(idx)}</span>}
                <div className={styles.cardOverlay}>
                  {mediaKind === "image" && field.width_key && field.height_key && src && (
                    <Tooltip content={messages.common.matchSize}>
                      <button
                        type="button"
                        className={styles.cardAction}
                        onClick={() => void applyImageSize(spec)}
                      >
                        {messages.common.matchSize}
                      </button>
                    </Tooltip>
                  )}
                  <Tooltip content={messages.common.remove}>
                    <button
                      type="button"
                      className={styles.cardAction}
                      onClick={() => commit(items.filter((_, i) => i !== idx))}
                      aria-label={fmt(messages.composer.removeImageAria, { index: idx + 1 })}
                    >
                      <IconClose size={12} />
                    </button>
                  </Tooltip>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {canAddMore && (
        <div className={styles.actionsRow}>
          <label
            htmlFor={`f-${field.key}`}
            className={`${styles.dropzone} ${dragOver ? styles.dragOver : ""}`}
            onDragOver={(e) => {
              if (!isExternalFileDrag(e.dataTransfer)) return;
              e.preventDefault();
              e.stopPropagation();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={(e) => {
              setDragOver(false);
              if (isInPageDrag(e.dataTransfer)) return;
              if (e.dataTransfer.files?.length) {
                e.preventDefault();
                e.stopPropagation();
                void addFiles(e.dataTransfer.files);
              }
            }}
          >
            <IconUpload size={14} />
            <span>{dropText}</span>
            <input
              id={`f-${field.key}`}
              type="file"
              accept={acceptForKind(mediaKind)}
              multiple={isMulti}
              className={styles.hiddenInput}
              onChange={(e) => {
                if (e.target.files?.length) void addFiles(e.target.files);
                e.target.value = "";
              }}
            />
          </label>

          {galleryOutputs.length > 0 && (
            <Popover
              open={galleryOpen}
              onOpenChange={setGalleryOpen}
              align="start"
              width={296}
              trigger={
                <Button
                  variant="secondary"
                  size="md"
                  iconOnly
                  onClick={() => setGalleryOpen((v) => !v)}
                  title={messages.composer.pickFromGallery}
                  aria-label={messages.composer.pickFromGallery}
                  className={styles.galleryBtn}
                >
                  <IconImage size={16} />
                </Button>
              }
            >
              <div className={styles.galleryTitle}>{messages.composer.pickFromGallery}</div>
              <ScrollArea
                className={styles.galleryScroll}
                contentClassName={styles.galleryGrid}
              >
                {galleryOutputs.slice(0, 24).map((o) => (
                  <Tooltip key={o.filename} content={o.filename}>
                    <button
                      type="button"
                      className={styles.galleryItem}
                      onClick={() => {
                        const ref = `output:${o.filename}`;
                        commit(isMulti ? [...items, ref] : [ref]);
                        setGalleryOpen(false);
                      }}
                    >
                      <img
                        src={resolveApiUrl(baseUrl, o.thumb_url ?? o.poster_url ?? o.url)}
                        alt={o.filename}
                        draggable={false}
                        loading="lazy"
                        decoding="async"
                      />
                    </button>
                  </Tooltip>
                ))}
              </ScrollArea>
            </Popover>
          )}
        </div>
      )}
    </div>
  );
}
