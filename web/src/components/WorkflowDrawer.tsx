import { useMemo, useState } from "react";
import type { GenerateProgressEvent, PipelineNode, RecipeEntry } from "../client";
import { useI18n } from "../i18n";
import { formatDurationMs } from "../imageActions";
import { Badge, Button, Drawer, Tooltip } from "../ui";
import styles from "./WorkflowDrawer.module.scss";

export interface WorkflowDrawerProps {
  open: boolean;
  onClose: () => void;
  recipe: RecipeEntry | null;
  params: Record<string, unknown>;
  activeStage: string | null;
  isGenerating: boolean;
  progress: GenerateProgressEvent | null;
  lastTimings: Record<string, number> | null;
  onOpenRecipeConfig: () => void;
}

const STAGE_ORDER = [
  "started",
  "vae_encode",
  "text_encode",
  "prepare_cond",
  "preprocess_refs",
  "denoise",
  "latent_upscale",
  "refine",
  "vae_decode",
  "audio_decode",
  "image_encode",
];

function getStageTiming(
  node: PipelineNode,
  timings: Record<string, number> | null,
): string | null {
  if (!timings) return null;
  if (node.stage === "vae_encode") {
    return timings.vae_encode_ms !== undefined
      ? formatDurationMs(timings.vae_encode_ms)
      : null;
  }
  if (node.stage === "text_encode") {
    const t = (timings.load_text_ms ?? 0) + (timings.encode_text_ms ?? 0);
    return t > 0 ? formatDurationMs(t) : null;
  }
  if (node.stage === "denoise") {
    return timings.denoise_ms !== undefined ? formatDurationMs(timings.denoise_ms) : null;
  }
  if (node.stage === "latent_upscale") {
    const t = (timings.upscale_ms ?? 0) + (timings.pass2_denoise_ms ?? 0);
    return t > 0 ? formatDurationMs(t) : null;
  }
  if (node.stage === "vae_decode") {
    const t = timings.vae_decode_ms ?? timings.video_vae_decode_ms;
    return t !== undefined ? formatDurationMs(t) : null;
  }
  if (node.stage === "audio_decode") {
    return timings.audio_vae_decode_ms !== undefined
      ? formatDurationMs(timings.audio_vae_decode_ms)
      : null;
  }
  if (node.stage === "image_encode") {
    return timings.image_encode_ms !== undefined
      ? formatDurationMs(timings.image_encode_ms)
      : null;
  }
  return null;
}

export function WorkflowDrawer({
  open,
  onClose,
  recipe,
  params,
  activeStage,
  isGenerating,
  progress,
  lastTimings,
  onOpenRecipeConfig,
}: WorkflowDrawerProps) {
  const { messages, fmt, recipeLabel, residencyLabel } = useI18n();
  const [selectedNodeId, setSelectedNodeId] = useState<string>("dit");

  const nodes = recipe?.pipeline?.nodes ?? [];
  const edges = recipe?.pipeline?.edges ?? [];

  const outgoingEdgeMap = useMemo(() => {
    const map = new Map<string, string[]>();
    for (const e of edges) {
      const list = map.get(e.from) ?? [];
      list.push(e.label);
      map.set(e.from, list);
    }
    return map;
  }, [edges]);

  const selectedNode =
    nodes.find((n) => n.id === selectedNodeId) ??
    nodes.find((n) => n.id === "dit") ??
    nodes[0] ??
    null;

  const activeOrderIdx = activeStage ? STAGE_ORDER.indexOf(activeStage) : -1;

  const getNodeState = (node: PipelineNode): "idle" | "running" | "done" => {
    if (node.kind === "adapter") {
      return (node.items?.length ?? 0) > 0 ? "done" : "idle";
    }
    if (!isGenerating) {
      return lastTimings && getStageTiming(node, lastTimings) ? "done" : "idle";
    }
    const idx = STAGE_ORDER.indexOf(node.stage);
    if (idx === -1 || activeOrderIdx === -1) return "idle";
    if (idx === activeOrderIdx) return "running";
    if (idx < activeOrderIdx) return "done";
    return "idle";
  };

  const subtitleParts: string[] = [];
  if (recipe) subtitleParts.push(recipeLabel(recipe));
  if (params.width && params.height) subtitleParts.push(`${params.width}×${params.height}`);
  if (params.steps) subtitleParts.push(`${params.steps} steps`);
  if (recipe?.residency) subtitleParts.push(residencyLabel(recipe.residency));

  return (
    <Drawer
      open={open}
      onClose={onClose}
      title={messages.workflow.title}
      subtitle={subtitleParts.join(" · ") || undefined}
      closeLabel={messages.common.close}
    >
      {!recipe || !recipe.pipeline ? (
        <div className={styles.empty}>
          <p>
            {recipe
              ? fmt(messages.workflow.emptyUnloaded, { recipe: recipe.id })
              : messages.workflow.emptyDisconnected}
          </p>
          {recipe && (
            <Button
              variant="primary"
              size="sm"
              onClick={() => {
                onClose();
                onOpenRecipeConfig();
              }}
            >
              {messages.workflow.configureAndLoad}
            </Button>
          )}
        </div>
      ) : (
        <>
          <div className={styles.summaryRow}>
            <Badge tone="neutral">
              {progress &&
              (progress.shot_count ?? 0) > 1 &&
              typeof progress.shot_index === "number"
                ? `${messages.workflow.pipelineFlow} · ${fmt(messages.composer.shotProgressPrefix, {
                    shot: progress.shot_index + 1,
                    shots: progress.shot_count ?? 1,
                  })}`
                : progress &&
                    (progress.batch_count ?? 1) > 1 &&
                    typeof progress.batch_index === "number"
                  ? `${messages.workflow.pipelineFlow} · ${fmt(messages.composer.batchProgressPrefix, {
                      batch: progress.batch_index + 1,
                      batches: progress.batch_count ?? 1,
                    })}`
                  : messages.workflow.pipelineFlow}
            </Badge>
            <div className={styles.legend}>
              <span className={styles.legendItem}>
                <i className={`${styles.dot} ${styles.dotRunning}`} />
                {messages.workflow.running}
              </span>
              <span className={styles.legendItem}>
                <i className={`${styles.dot} ${styles.dotDone}`} />
                {messages.workflow.ready}
              </span>
            </div>
          </div>

          <div className={styles.flow}>
            {nodes.map((node, idx) => {
              const state = getNodeState(node);
              const timing = getStageTiming(node, lastTimings);
              const isSelected = selectedNode?.id === node.id;
              const stepBadge =
                state === "running" &&
                progress &&
                progress.step > 0 &&
                progress.total_steps > 0 &&
                ((node.stage === "denoise" && progress.stage === "denoise") ||
                  (node.stage === "latent_upscale" && progress.stage === "refine"))
                  ? `${progress.step}/${progress.total_steps}`
                  : null;
              const edgeLabels = outgoingEdgeMap.get(node.id);

              return (
                <div key={node.id}>
                  <button
                    type="button"
                    className={[
                      styles.nodeCard,
                      isSelected ? styles.selected : "",
                      state === "running" ? styles.running : "",
                    ]
                      .filter(Boolean)
                      .join(" ")}
                    onClick={() => setSelectedNodeId(node.id)}
                  >
                    <div className={styles.nodeTop}>
                      <span className={styles.nodeTitle}>{node.title}</span>
                      {stepBadge ? (
                        <Badge tone="accent" mono>
                          {stepBadge}
                        </Badge>
                      ) : timing ? (
                        <Badge tone="ok" mono>
                          {timing}
                        </Badge>
                      ) : (
                        <i
                          className={`${styles.dot} ${
                            state === "running"
                              ? styles.dotRunning
                              : state === "done"
                                ? styles.dotDone
                                : ""
                          }`}
                        />
                      )}
                    </div>
                    <span className={styles.nodePrecision}>{node.precision}</span>
                    {node.subtitle && (
                      <Tooltip content={node.subtitle}>
                        <span className={styles.nodeSub}>{node.subtitle}</span>
                      </Tooltip>
                    )}
                  </button>

                  {idx < nodes.length - 1 && edgeLabels && edgeLabels.length > 0 && (
                    <div className={styles.edge}>{edgeLabels.join(" · ")}</div>
                  )}
                </div>
              );
            })}
          </div>

          {selectedNode && (
            <div key={selectedNode.id} className={styles.inspector}>
              <div className={styles.inspectorHead}>
                <span className={styles.inspectorTitle}>
                  {messages.workflow.nodeDetails} · {selectedNode.title}
                </span>
                <Badge tone="accent" mono>
                  {selectedNode.kind}
                </Badge>
              </div>

              <div className={styles.kvList}>
                {Object.entries(selectedNode.details).map(([k, v]) => (
                  <div key={k} className={styles.kvRow}>
                    <span>{k}</span>
                    <code>{v}</code>
                  </div>
                ))}
              </div>

              {selectedNode.kind === "adapter" && (
                <div className={styles.loraList}>
                  {(selectedNode.items ?? []).length === 0 ? (
                    <span className={styles.nodeSub}>{messages.workflow.noLoras}</span>
                  ) : (
                    (selectedNode.items ?? []).map((lora, idx) => {
                      const name = lora.name || lora.path || "";
                      return (
                        <div key={`${name}-${idx}`} className={styles.loraItem}>
                          <Tooltip content={name}>
                            <code>{name}</code>
                          </Tooltip>
                          <span>{lora.strength.toFixed(2)}</span>
                        </div>
                      );
                    })
                  )}
                </div>
              )}
            </div>
          )}
        </>
      )}
    </Drawer>
  );
}
