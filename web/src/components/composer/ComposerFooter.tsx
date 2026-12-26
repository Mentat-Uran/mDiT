import type { GenerateProgressEvent } from "../../client";
import { useI18n } from "../../i18n";
import { Alert, Button, IconSpark, IconStop } from "../../ui";
import styles from "../ComposerPanel.module.scss";

export interface ComposerFooterProps {
  isLoaded: boolean;
  isLoadingRecipe: boolean;
  isGenerating: boolean;
  isCancelling: boolean;
  canGenerate: boolean;
  hasRequiredFilled: boolean;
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
  progress,
  activeStage,
  elapsedSec,
  generationError,
  onDismissError,
  onGenerate,
  onCancel,
}: ComposerFooterProps) {
  const { messages, fmt, stageLabel } = useI18n();

  const pct = Math.max(
    0,
    Math.min(100, Math.round((progress?.progress ?? (isGenerating ? 0.05 : 0)) * 100)),
  );
  const currentStageText = isCancelling
    ? messages.composer.interrupting
    : activeStage
      ? stageLabel(activeStage)
      : messages.common.loading;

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

      {isGenerating && (
        <div className={styles.progressBox}>
          <div className={styles.progressTop}>
            <span className={styles.progressStage}>{currentStageText}</span>
            <span className={styles.progressStat}>
              {progress?.stage === "denoise" && progress.total_steps > 0
                ? `${progress.step}/${progress.total_steps} · ${(progress.step_ms / 1000).toFixed(2)}s`
                : `${pct}% · ${fmt(messages.composer.elapsed, { sec: elapsedSec.toFixed(1) })}`}
            </span>
          </div>
          <div className={styles.progressTrack}>
            <div className={styles.progressFill} style={{ width: `${pct}%` }} />
          </div>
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
          <span>{!isLoaded ? messages.composer.loadFirst : messages.composer.generate}</span>
          {isLoaded && <kbd className={styles.kbd}>Ctrl↵</kbd>}
        </Button>
      )}
    </div>
  );
}
