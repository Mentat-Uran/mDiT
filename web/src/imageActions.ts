import { formatMessage, getMessages, type Locale } from "./i18n";

interface FilePickerAcceptType {
  description?: string;
  accept: Record<string, string[]>;
}

interface SaveFilePickerOptions {
  suggestedName?: string;
  types?: FilePickerAcceptType[];
}

interface FileSystemWritable {
  write(data: Blob): Promise<void>;
  close(): Promise<void>;
}

interface FileSystemFileHandleLike {
  createWritable(): Promise<FileSystemWritable>;
}

declare global {
  interface Window {
    showSaveFilePicker?: (
      options?: SaveFilePickerOptions,
    ) => Promise<FileSystemFileHandleLike>;
  }
}

async function blobToPngBlob(blob: Blob, locale: Locale): Promise<Blob> {
  if (blob.type === "image/png") {
    return blob;
  }
  const errMsgs = getMessages(locale).errors;
  const bitmap = await createImageBitmap(blob);
  const canvas = document.createElement("canvas");
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    bitmap.close();
    throw new Error(errMsgs.canvasUnavailable);
  }
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((out) => {
      if (out) resolve(out);
      else reject(new Error(errMsgs.pngConvertFailed));
    }, "image/png");
  });
}

export async function copyImageToClipboard(
  imageUrl: string,
  locale: Locale = "en",
): Promise<void> {
  const errMsgs = getMessages(locale).errors;
  if (!navigator.clipboard || typeof ClipboardItem === "undefined") {
    throw new Error(errMsgs.imageClipboardUnsupported);
  }
  const resp = await fetch(imageUrl, { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(formatMessage(errMsgs.fetchImageFailed, { status: resp.status }));
  }
  const rawBlob = await resp.blob();
  const pngBlob = await blobToPngBlob(rawBlob, locale);
  await navigator.clipboard.write([new ClipboardItem({ "image/png": pngBlob })]);
}

export async function saveImageAs(
  imageUrl: string,
  filename: string,
  mimeType: string,
  locale: Locale = "en",
): Promise<"saved" | "cancelled"> {
  const errMsgs = getMessages(locale).errors;
  const resp = await fetch(imageUrl, { cache: "no-store" });
  if (!resp.ok) {
    throw new Error(formatMessage(errMsgs.fetchImageFailed, { status: resp.status }));
  }
  const blob = await resp.blob();

  if (typeof window.showSaveFilePicker === "function") {
    const ext = filename.includes(".")
      ? `.${filename.split(".").pop()?.toLowerCase()}`
      : ".png";
    try {
      const handle = await window.showSaveFilePicker({
        suggestedName: filename,
        types: [
          {
            description: "Image",
            accept: {
              [mimeType || "image/png"]: [ext],
            },
          },
        ],
      });
      const writable = await handle.createWritable();
      await writable.write(blob);
      await writable.close();
      return "saved";
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return "cancelled";
      }
    }
  }

  const objectUrl = URL.createObjectURL(blob);
  try {
    const a = document.createElement("a");
    a.href = objectUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    return "saved";
  } finally {
    setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  }
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatDurationMs(ms: number | undefined): string {
  if (ms === undefined || Number.isNaN(ms)) return "-";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}
