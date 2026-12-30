import { useCallback, useEffect, useRef, useState } from "react";
import {
  isVideoOutput,
  type LoraEntry,
  type MditClient,
  type OutputItem,
  type OutputMetaPatch,
} from "../../client";
import { itemFavorite, itemRating } from "../../galleryView";
import type { PushToast } from "../../hooks/useToasts";
import { useI18n } from "../../i18n";
import { formatBytes, formatDurationMs } from "../../imageActions";
import {
  buildExportableRequestJson,
  extractNegativePrompt,
  extractPromptText,
  formatParamValue,
  formatTimestamp,
  shortPathName,
} from "../../outputMeta";
import {
  getCachedPromptTranslation,
  setCachedPromptTranslation,
} from "../../promptTranslationCache";
import {
  Badge,
  Button,
  DockPanel,
  IconCopy,
  IconReuse,
  InspectorSection,
  KvGrid,
  KvItem,
  LoraList,
  ScrollArea,
} from "../../ui";
import { FavoriteButton, StarRating } from "../ImageRatingBar";
import styles from "../Lightbox.module.scss";

export interface ImageInspectorContentProps {
  active: boolean;
  item: OutputItem;
  client?: MditClient;
  canTranslate?: boolean;
  onToast?: PushToast;
  onUpdateOutputMeta?: (filename: string, patch: OutputMetaPatch) => Promise<void>;
  onCopyText: (label: string, text: string) => void;
}

export function ImageInspectorContent({
  active,
  item,
  client,
  canTranslate = false,
  onToast,
  onUpdateOutputMeta,
  onCopyText,
}: ImageInspectorContentProps) {
  const { locale, messages, timingLabel, residencyLabel } = useI18n();
  const meta = item.meta;
  const metaParams = meta?.params ?? null;
  const promptText = extractPromptText(meta);
  const negPromptText = extractNegativePrompt(meta);

  const [cacheVersion, setCacheVersion] = useState(0);
  const [showTranslated, setShowTranslated] = useState(false);
  const [isTranslating, setIsTranslating] = useState(false);
  const [streamingText, setStreamingText] = useState("");
  const abortRef = useRef<AbortController | null>(null);
  const reqIdRef = useRef<string | null>(null);

  void cacheVersion;
  const cachedTranslation = promptText
    ? getCachedPromptTranslation(locale, promptText)
    : undefined;

  const cancelTranslation = useCallback(() => {
    const reqId = reqIdRef.current;
    if (reqId && client) {
      void client.cancelRequest(reqId).catch(() => {});
    }
    abortRef.current?.abort();
  }, [client]);

  // Reset toggle & cancel in-flight translation when image, locale, or host closes.
  useEffect(() => {
    cancelTranslation();
    setShowTranslated(false);
    setStreamingText("");
  }, [item.filename, locale, active, cancelTranslation]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleToggleTranslate = useCallback(async () => {
    if (!promptText) return;
    if (isTranslating) {
      cancelTranslation();
      return;
    }
    if (showTranslated) {
      setShowTranslated(false);
      return;
    }
    if (cachedTranslation !== undefined) {
      setShowTranslated(true);
      return;
    }
    if (!client || !canTranslate) return;

    const ctrl = new AbortController();
    abortRef.current = ctrl;
    reqIdRef.current = null;
    setIsTranslating(true);
    setShowTranslated(true);
    setStreamingText("");

    let acc = "";
    try {
      const outcome = await client.promptAssistStream(
        { mode: "translate", prompt: promptText, target_lang: locale },
        {
          onAccepted: (reqId) => {
            reqIdRef.current = reqId;
          },
          onDelta: (ev) => {
            acc += ev.delta;
            setStreamingText(acc);
          },
        },
        ctrl.signal,
      );
      if (outcome.cancelled) {
        setShowTranslated(false);
        setStreamingText("");
        return;
      }
      if (outcome.result) {
        const finalText = outcome.result.text;
        setCachedPromptTranslation(locale, promptText, finalText);
        setCacheVersion((v) => v + 1);
        setStreamingText("");
      }
    } catch (err) {
      setShowTranslated(false);
      setStreamingText("");
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      onToast?.(
        "error",
        err instanceof Error ? err.message : messages.composer.promptAssistFailed,
      );
    } finally {
      abortRef.current = null;
      reqIdRef.current = null;
      setIsTranslating(false);
    }
  }, [
    cachedTranslation,
    canTranslate,
    cancelTranslation,
    client,
    isTranslating,
    locale,
    messages.composer.promptAssistFailed,
    onToast,
    promptText,
    showTranslated,
  ]);

  const displayedPrompt = showTranslated
    ? isTranslating
      ? streamingText || promptText
      : cachedTranslation ?? promptText
    : promptText;

  const rawShots = Array.isArray(metaParams?.shots)
    ? (metaParams.shots as Array<Record<string, unknown>>)
    : [];
  const storyboardShots = rawShots.filter(
    (s) => s && typeof s === "object" && typeof s.prompt === "string",
  );
  const scalarParams = metaParams
    ? Object.entries(metaParams).filter(
        ([k]) => k !== "prompt" && k !== "negative_prompt" && k !== "shots",
      )
    : [];
  const modelEntries = meta?.models ? Object.entries(meta.models) : [];
  const timingEntries = meta?.timings
    ? Object.entries(meta.timings).filter(([, v]) => typeof v === "number" && v > 0.01)
    : [];

  return (
    <>
      <InspectorSection
        title={messages.lightbox.fileAndRecipe}
        end={
          meta?.recipe ? (
            <Badge tone="accent" mono>
              {meta.recipe}
            </Badge>
          ) : undefined
        }
      >
        <KvGrid>
          <KvItem
            label={messages.lightbox.resolution}
            value={item.width && item.height ? `${item.width} × ${item.height}` : "-"}
          />
          <KvItem
            label={messages.lightbox.sizeFormat}
            value={
              isVideoOutput(item)
                ? item.duration_sec && item.duration_sec > 0
                  ? `${formatBytes(item.size_bytes)} · ${item.duration_sec.toFixed(1)}s`
                  : formatBytes(item.size_bytes)
                : `${formatBytes(item.size_bytes)} · ${item.mime_type
                    .replace("image/", "")
                    .toUpperCase()}`
            }
          />
          {meta?.residency && (
            <KvItem
              label={messages.lightbox.residency}
              value={residencyLabel(meta.residency)}
            />
          )}
          <KvItem
            label={messages.lightbox.createdAt}
            value={formatTimestamp(meta?.created_at_ms ?? item.modified_ms)}
          />
        </KvGrid>
        {onUpdateOutputMeta && (
          <div className={styles.ratingRow}>
            <span className={styles.ratingLabel}>{messages.gallery.ratingLabel}</span>
            <div className={styles.ratingControls}>
              <StarRating
                value={itemRating(item)}
                size="md"
                onChange={(next) =>
                  void onUpdateOutputMeta(item.filename, { rating: next })
                }
              />
              <FavoriteButton
                active={itemFavorite(item)}
                size="md"
                onToggle={() =>
                  void onUpdateOutputMeta(item.filename, {
                    favorite: !itemFavorite(item),
                  })
                }
              />
            </div>
          </div>
        )}
      </InspectorSection>

      {!meta ? (
        <div className={styles.emptyMeta}>{messages.lightbox.noMeta}</div>
      ) : (
        <>
          {promptText && (
            <InspectorSection
              title={messages.lightbox.prompt}
              end={
                <div className={styles.promptHeadActions}>
                  {client && (
                    <Button
                      variant="ghost"
                      size="xs"
                      active={showTranslated && !isTranslating}
                      disabled={
                        !isTranslating &&
                        !showTranslated &&
                        !canTranslate &&
                        cachedTranslation === undefined
                      }
                      onClick={() => void handleToggleTranslate()}
                    >
                      {isTranslating
                        ? messages.lightbox.stopTranslate
                        : showTranslated
                          ? messages.lightbox.showOriginalPrompt
                          : messages.lightbox.translatePrompt}
                    </Button>
                  )}
                  <Button
                    variant="ghost"
                    size="xs"
                    onClick={() => onCopyText(messages.lightbox.prompt, displayedPrompt)}
                  >
                    {messages.common.copy}
                  </Button>
                </div>
              }
            >
              <div
                className={`${styles.promptBox} ${
                  isTranslating ? styles.promptTranslating : ""
                }`}
              >
                {displayedPrompt}
              </div>
            </InspectorSection>
          )}

          {negPromptText && (
            <InspectorSection
              title={messages.lightbox.negativePrompt}
              end={
                <Button
                  variant="ghost"
                  size="xs"
                  onClick={() =>
                    onCopyText(messages.lightbox.negativePrompt, negPromptText)
                  }
                >
                  {messages.common.copy}
                </Button>
              }
            >
              <div className={`${styles.promptBox} ${styles.promptNeg}`}>
                {negPromptText}
              </div>
            </InspectorSection>
          )}

          {storyboardShots.length > 0 && (
            <InspectorSection
              title={`${messages.composer.storyboardTitle} (${storyboardShots.length})`}
            >
              <div className={styles.shotList} data-testid="inspector-storyboard-shots">
                {storyboardShots.map((shot, idx) => {
                  const shotPrompt = String(shot.prompt ?? "");
                  const rawDur = Number(shot.duration_sec);
                  const rawFrames = Number(shot.frames);
                  const secLabel =
                    Number.isFinite(rawDur) && rawDur > 0
                      ? `${rawDur.toFixed(1)}s`
                      : Number.isFinite(rawFrames) && rawFrames > 0
                        ? `${(rawFrames / 24).toFixed(1)}s`
                        : null;
                  const seedVal =
                    shot.seed !== null && shot.seed !== undefined && shot.seed !== ""
                      ? String(shot.seed)
                      : null;
                  return (
                    <div key={idx} className={styles.shotCard}>
                      <div className={styles.shotHead}>
                        <div className={styles.shotMeta}>
                          <span className={styles.shotTag}>{`S${idx + 1}`}</span>
                          {secLabel && <span>{secLabel}</span>}
                          {seedVal && <span>{`seed ${seedVal}`}</span>}
                        </div>
                        {shotPrompt && (
                          <Button
                            variant="ghost"
                            size="xs"
                            onClick={() =>
                              onCopyText(`S${idx + 1} ${messages.lightbox.prompt}`, shotPrompt)
                            }
                          >
                            {messages.common.copy}
                          </Button>
                        )}
                      </div>
                      {shotPrompt && (
                        <div className={styles.shotPrompt}>{shotPrompt}</div>
                      )}
                    </div>
                  );
                })}
              </div>
            </InspectorSection>
          )}

          {scalarParams.length > 0 && (
            <InspectorSection
              title={`${messages.lightbox.parameters} (${scalarParams.length})`}
            >
              <KvGrid>
                {scalarParams.map(([k, v]) => (
                  <KvItem
                    key={k}
                    label={messages.fields[k]?.label ?? k}
                    value={formatParamValue(v)}
                  />
                ))}
              </KvGrid>
            </InspectorSection>
          )}

          {modelEntries.length > 0 && (
            <InspectorSection title={messages.lightbox.models}>
              <KvGrid>
                {modelEntries.map(([k, v]) => {
                  if (Array.isArray(v)) {
                    const loras = (v as LoraEntry[]).map((l) => {
                      const raw = l.path || l.name || "";
                      return {
                        label: shortPathName(raw),
                        tooltip: raw,
                        strength: l.strength,
                      };
                    });
                    return (
                      <div key={k} className={styles.kvFull}>
                        <InspectorSection
                          title={`${messages.modelSlots[k] ?? k} (${loras.length})`}
                        >
                          <LoraList items={loras} emptyLabel={messages.common.none} />
                        </InspectorSection>
                      </div>
                    );
                  }
                  const raw = String(v ?? "");
                  return (
                    <KvItem
                      key={k}
                      full
                      label={messages.modelSlots[k] ?? k}
                      value={shortPathName(raw) || "-"}
                      tooltip={raw || undefined}
                    />
                  );
                })}
              </KvGrid>
            </InspectorSection>
          )}

          {timingEntries.length > 0 && (
            <InspectorSection title={messages.lightbox.timings}>
              <KvGrid>
                {timingEntries.map(([k, v]) => (
                  <KvItem key={k} label={timingLabel(k)} value={formatDurationMs(v)} />
                ))}
              </KvGrid>
            </InspectorSection>
          )}
        </>
      )}
    </>
  );
}

export interface LightboxInspectorProps {
  open: boolean;
  isLightboxOpen: boolean;
  item: OutputItem;
  client?: MditClient;
  canTranslate?: boolean;
  onToast?: PushToast;
  onUpdateOutputMeta?: (filename: string, patch: OutputMetaPatch) => Promise<void>;
  onReuseParams: (item: OutputItem) => void;
  onCopyText: (label: string, text: string) => void;
  onClose: () => void;
}

export function LightboxInspector({
  open,
  isLightboxOpen,
  item,
  client,
  canTranslate = false,
  onToast,
  onUpdateOutputMeta,
  onReuseParams,
  onCopyText,
  onClose,
}: LightboxInspectorProps) {
  const { messages } = useI18n();
  const meta = item.meta;
  const metaParams = meta?.params ?? null;
  const canReuse = Boolean(metaParams && Object.keys(metaParams).length > 0);
  const requestJson = buildExportableRequestJson(meta);

  return (
    <DockPanel
      side="right"
      open={open}
      width={340}
      disableTransition={!isLightboxOpen}
      ariaLabel={messages.lightbox.inspector}
      className={!isLightboxOpen ? styles.sideClosing : ""}
      innerClassName={styles.side}
    >
      <ScrollArea
        className={styles.sideScroll}
        contentClassName={styles.sideScrollContent}
      >
        <ImageInspectorContent
          active={open && isLightboxOpen}
          item={item}
          client={client}
          canTranslate={canTranslate}
          onToast={onToast}
          onUpdateOutputMeta={onUpdateOutputMeta}
          onCopyText={onCopyText}
        />
      </ScrollArea>

      {(canReuse || requestJson) && (
        <div className={styles.sideFoot}>
          {canReuse && (
            <Button
              variant="primary"
              size="sm"
              onClick={() => {
                onReuseParams(item);
                onClose();
              }}
            >
              <IconReuse size={14} />
              <span>{messages.stage.reuseParams}</span>
            </Button>
          )}
          {requestJson && (
            <Button
              variant="secondary"
              size="sm"
              onClick={() => onCopyText("Request JSON", requestJson)}
            >
              <IconCopy size={14} />
              <span>{messages.stage.copyRequestJson}</span>
            </Button>
          )}
        </div>
      )}
    </DockPanel>
  );
}
