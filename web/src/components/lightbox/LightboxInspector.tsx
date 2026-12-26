import type { LoraEntry, OutputItem } from "../../client";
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
import styles from "../Lightbox.module.scss";

export interface LightboxInspectorProps {
  open: boolean;
  isLightboxOpen: boolean;
  item: OutputItem;
  onReuseParams: (item: OutputItem) => void;
  onCopyText: (label: string, text: string) => void;
  onClose: () => void;
}

export function LightboxInspector({
  open,
  isLightboxOpen,
  item,
  onReuseParams,
  onCopyText,
  onClose,
}: LightboxInspectorProps) {
  const { messages, timingLabel, residencyLabel } = useI18n();
  const meta = item.meta;
  const metaParams = meta?.params ?? null;
  const promptText = extractPromptText(meta);
  const negPromptText = extractNegativePrompt(meta);

  const scalarParams = metaParams
    ? Object.entries(metaParams).filter(
        ([k]) => k !== "prompt" && k !== "negative_prompt",
      )
    : [];
  const modelEntries = meta?.models ? Object.entries(meta.models) : [];
  const timingEntries = meta?.timings
    ? Object.entries(meta.timings).filter(([, v]) => typeof v === "number" && v > 0.01)
    : [];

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
              value={`${formatBytes(item.size_bytes)} · ${item.mime_type
                .replace("image/", "")
                .toUpperCase()}`}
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
        </InspectorSection>

        {!meta ? (
          <div className={styles.emptyMeta}>{messages.lightbox.noMeta}</div>
        ) : (
          <>
            {promptText && (
              <InspectorSection
                title={messages.lightbox.prompt}
                end={
                  <Button
                    variant="ghost"
                    size="xs"
                    onClick={() => onCopyText(messages.lightbox.prompt, promptText)}
                  >
                    {messages.common.copy}
                  </Button>
                }
              >
                <div className={styles.promptBox}>{promptText}</div>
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
                        return { label: shortPathName(raw), tooltip: raw, strength: l.strength };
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
