import type { GenerateProgressEvent } from "../../client";
import { useI18n } from "../../i18n";
import { Alert, Button, IconSpark, IconStop, NumberField } from "../../ui";
import styles from "../ComposerPanel.module.scss";

export interface ComposerFooterProps {
  isLoaded: boolean;
  isLoadingRecipe: boolean;
  isGenerating: boolean;
  isCancelling: boolean;
  canGenerate: boolean;
  hasRequiredFilled: boolean;
  batchCount?: number;
  batchSize?: number;
  onChangeBatchCount?: (next: number) => void;
  onChangeBatchSize?: (next: number) => void;
  progress: GenerateProgressEvent | null;
  activeStage: string | null;
  elapsedSec: number;
  generationError: string | null;
  onDismissError?: () => void;
  onGenerate: () => void;
  onCancel: () => void;
}

export function ComposerFooter({
  isLoaded,
  isLoadingRecipe,
  isGenerating,
  isCancelling,
  canGenerate,
  hasRequiredFilled,
  batchCount = 1,
  batchSize = 1,
  onChangeBatchCount,
  onChangeBatchSize,
  progress,
  activeStage,
  elapsedSec,
  generationError,
  onDismissError,
  onGenerate,
  onCancel,
}: ComposerFooterProps) {
  const { messages, fmt, stageLabel } = useI18n();

  const totalImages = Math.max(1, batchCount) * Math.max(1, batchSize);
  const pct = Math.max(
    0,
    Math.min(100, Math.round((progress?.progress ?? (isGenerating ? 0.05 : 0)) * 100)),
  );
  const baseStageText = isCancelling
    ? messages.composer.interrupting
    : activeStage
      ? stageLabel(activeStage)
      : messages.common.loading;

  const isStoryboardShot =
    !isCancelling &&
    progress != null &&
    (progress.shot_count ?? 0) > 1 &&
    typeof progress.shot_index === "number" &&
    typeof progress.shot_progress === "number";

  const isMultiBatch =
    !isCancelling &&
    !isStoryboardShot &&
    progress != null &&
    (progress.shot_count ?? 0) <= 1 &&
    (progress.batch_count ?? 1) > 1 &&
    typeof progress.batch_index === "number";

  const hasDualProgress = isStoryboardShot || isMultiBatch;

  const subProgressFraction = isStoryboardShot
    ? (progress?.shot_progress ?? 0)
    : isMultiBatch
      ? typeof progress?.batch_progress === "number"
        ? progress.batch_progress
        : progress && progress.total_steps > 0
          ? progress.step / progress.total_steps
          : 0
      : 0;

  const subPct = hasDualProgress
    ? Math.max(0, Math.min(100, Math.round(subProgressFraction * 100)))
    : 0;

  const overallLabel = isStoryboardShot && progress
    ? fmt(messages.composer.storyboardOverall, {
        shot: (progress.shot_index ?? 0) + 1,
        shots: progress.shot_count ?? 1,
      })
    : isMultiBatch && progress
      ? fmt(messages.composer.batchOverall, {
          batch: (progress.batch_index ?? 0) + 1,
          batches: progress.batch_count ?? 1,
        })
      : baseStageText;

  const isStepStage =
    (progress?.stage === "denoise" || progress?.stage === "refine") &&
    progress.step > 0 &&
    progress.total_steps > 0;

  const subInternalStat = isStepStage && progress
    ? `${progress.step}/${progress.total_steps} · ${(progress.step_ms / 1000).toFixed(2)}s`
    : `${subPct}%`;

  return (
    <div className={styles.footer}>
      {generationError && !isGenerating && (
        <Alert
          tone="error"
          title={messages.composer.generationErrorTitle}
          onDismiss={onDismissError}
          dismissLabel={messages.common.close}
          scrollable
        >
          <p className={styles.errorText}>{generationError}</p>
        </Alert>
      )}

      {!isGenerating && onChangeBatchCount && onChangeBatchSize && (
        <div className={styles.batchBar}>
          <div className={styles.batchGrid}>
            <div className={styles.batchField}>
              <label htmlFor="mdit-batch-count" className={styles.batchLabel}>
                {messages.composer.batchCount}
              </label>
              <NumberField
                id="mdit-batch-count"
                ariaLabel={messages.composer.batchCount}
                value={batchCount}
                defaultValue={1}
                min={1}
                max={64}
                step={1}
                integer
                onChange={onChangeBatchCount}
              />
            </div>
            <div className={styles.batchField}>
              <label htmlFor="mdit-batch-size" className={styles.batchLabel}>
                {messages.composer.batchSize}
              </label>
              <NumberField
                id="mdit-batch-size"
                ariaLabel={messages.composer.batchSize}
                value={batchSize}
                defaultValue={1}
                min={1}
                max={16}
                step={1}
                integer
                onChange={onChangeBatchSize}
              />
            </div>
          </div>
        </div>
      )}

      {isGenerating && (
        <div className={styles.progressBox}>
          {hasDualProgress && progress ? (
            <>
              <div className={styles.progressTop}>
                <span className={styles.progressStage}>{overallLabel}</span>
                <span className={styles.progressStat}>
                  {`${pct}% · ${fmt(messages.composer.elapsed, { sec: elapsedSec.toFixed(1) })}`}
                </span>
              </div>
              <div className={styles.progressTrack}>
                <div className={styles.progressFill} style={{ width: `${pct}%` }} />
              </div>
              <div className={styles.subProgress} data-testid="sub-item-progress">
                <div className={styles.subProgressTop}>
                  <span className={styles.subProgressStage}>{baseStageText}</span>
                  <span className={styles.progressStat}>{subInternalStat}</span>
                </div>
                <div className={styles.subProgressTrack}>
                  <div className={styles.subProgressFill} style={{ width: `${subPct}%` }} />
                </div>
              </div>
            </>
          ) : (
            <>
              <div className={styles.progressTop}>
                <span className={styles.progressStage}>{baseStageText}</span>
                <span className={styles.progressStat}>
                  {isStepStage && progress
                    ? `${progress.step}/${progress.total_steps} · ${(progress.step_ms / 1000).toFixed(2)}s`
                    : `${pct}% · ${fmt(messages.composer.elapsed, { sec: elapsedSec.toFixed(1) })}`}
                </span>
              </div>
              <div className={styles.progressTrack}>
                <div className={styles.progressFill} style={{ width: `${pct}%` }} />
              </div>
            </>
          )}
        </div>
      )}

      {isGenerating ? (
        <Button
          variant="danger"
          size="lg"
          fullWidth
          disabled={isCancelling}
          onClick={onCancel}
        >
          <IconStop size={14} />
          <span>
            {isCancelling ? messages.composer.cancelling : messages.composer.cancelGeneration}
          </span>
        </Button>
      ) : (
        <Button
          variant="primary"
          size="lg"
          fullWidth
          disabled={!canGenerate || !isLoaded || isLoadingRecipe || !hasRequiredFilled}
          onClick={onGenerate}
        >
          <IconSpark size={15} />
          <span>
            {!isLoaded
              ? messages.composer.loadFirst
              : totalImages > 1
                ? fmt(messages.composer.generateBatch, { total: totalImages })
                : messages.composer.generate}
          </span>
          {isLoaded && <kbd className={styles.kbd}>Ctrl↵</kbd>}
        </Button>
      )}
    </div>
  );
}
