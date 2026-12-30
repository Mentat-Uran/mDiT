import { useMemo, useState } from "react";
import type { FieldSpec, StoryboardShotInput } from "../client";
import { useI18n } from "../i18n";
import {
  Button,
  IconChevronDown,
  IconChevronUp,
  IconClose,
  IconPlus,
  Input,
  Textarea,
} from "../ui";
import styles from "./StoryboardField.module.scss";

const NATIVE_FPS = 24;

function snapNativeFrames(n: number): number {
  let f = Math.max(5, Math.min(362, Math.round(n)));
  while (f % 17 !== 5) {
    if (f >= 362) {
      f -= 1;
      while (f % 17 !== 5 && f > 5) f -= 1;
      break;
    }
    f += 1;
  }
  return f;
}

function durationToNativeFrames(sec: number): number {
  return snapNativeFrames(Math.round(Math.max(0.2, sec) * NATIVE_FPS));
}

function resolveShotDurationSec(
  shot: StoryboardShotInput & { frames?: number | null },
  fallbackSec: number,
): number {
  if (typeof shot.duration_sec === "number" && Number.isFinite(shot.duration_sec) && shot.duration_sec > 0) {
    return shot.duration_sec;
  }
  if (typeof shot.frames === "number" && Number.isFinite(shot.frames) && shot.frames > 0) {
    return Math.round((shot.frames / NATIVE_FPS) * 10) / 10;
  }
  return fallbackSec;
}

function formatDurationInput(val: number): string {
  const rounded = Math.round(val * 100) / 100;
  return String(rounded);
}

export interface StoryboardFieldProps {
  field: FieldSpec;
  params: Record<string, unknown>;
  value: unknown;
  canQuickGenerate: boolean;
  onGenerate: () => void;
  onChange: (next: StoryboardShotInput[]) => void;
  onPatchParams: (patch: Record<string, unknown>) => void;
}

export function StoryboardField({
  field,
  params,
  value,
  canQuickGenerate,
  onGenerate,
  onChange,
  onPatchParams,
}: StoryboardFieldProps) {
  const { messages, fmt } = useI18n();
  const [durDrafts, setDurDrafts] = useState<Record<number, string>>({});
  const shots: Array<StoryboardShotInput & { frames?: number | null }> = Array.isArray(value)
    ? (value as Array<StoryboardShotInput & { frames?: number | null }>)
    : [];

  const outputFps = Math.max(1, Number(params.fps ?? NATIVE_FPS) || NATIVE_FPS);
  const defaultDurationSec = useMemo(() => {
    const rawDur = Number(params.duration_sec);
    return Number.isFinite(rawDur) && rawDur > 0 ? rawDur : 3.0;
  }, [params.duration_sec]);

  const transition = String(params.transition ?? "fade");
  const transitionSec =
    transition === "cut" ? 0 : Math.max(0, Number(params.transition_sec ?? 0.35) || 0);
  const maxShots = field.max ?? 24;

  const estimatedTotalSec = useMemo(() => {
    if (shots.length === 0) return 0;
    const durs = shots.map((s) => {
      const targetSec = resolveShotDurationSec(s, defaultDurationSec);
      return durationToNativeFrames(targetSec) / NATIVE_FPS;
    });
    const minDur = Math.min(...durs);
    const fade =
      transition !== "cut" && transitionSec > 0.01 && shots.length >= 2
        ? Math.min(transitionSec, minDur * 0.45)
        : 0;
    const sum = durs.reduce((a, b) => a + b, 0);
    return Math.max(0, sum - fade * (shots.length - 1));
  }, [defaultDurationSec, shots, transition, transitionSec]);

  if (shots.length === 0) {
    return (
      <button
        type="button"
        className={styles.enableBtn}
        onClick={() => {
          const seedPrompt = typeof params.prompt === "string" ? params.prompt.trim() : "";
          onChange([
            { prompt: seedPrompt, duration_sec: defaultDurationSec, seed: null },
            { prompt: "", duration_sec: defaultDurationSec, seed: null },
          ]);
        }}
      >
        <IconPlus size={12} />
        <span>{messages.composer.enableStoryboard}</span>
      </button>
    );
  }

  const updateShot = (idx: number, patch: Partial<StoryboardShotInput>) => {
    const next = shots.map((s, i) => {
      if (i !== idx) return s;
      const merged: StoryboardShotInput & { frames?: number | null } = { ...s, ...patch };
      if ("duration_sec" in patch) {
        delete merged.frames;
      }
      return merged;
    });
    onChange(next);
  };

  const moveShot = (idx: number, delta: number) => {
    const target = idx + delta;
    if (target < 0 || target >= shots.length) return;
    setDurDrafts({});
    const next = [...shots];
    const [moved] = next.splice(idx, 1);
    next.splice(target, 0, moved);
    onChange(next);
  };

  const removeShot = (idx: number) => {
    setDurDrafts({});
    const next = shots.filter((_, i) => i !== idx);
    onChange(next);
  };

  const exitStoryboard = () => {
    const firstPrompt = shots[0]?.prompt ?? "";
    const firstDur = shots[0]?.duration_sec;
    onPatchParams({
      shots: [],
      ...(firstPrompt.trim() ? { prompt: firstPrompt } : {}),
      ...(typeof firstDur === "number" && firstDur > 0 ? { duration_sec: firstDur } : {}),
    });
  };

  return (
    <div className={styles.container}>
      <div className={styles.header}>
        <div className={styles.headerLeft}>
          <span className={styles.title}>{messages.composer.storyboardTitle}</span>
          <span className={styles.summaryPill}>
            {fmt(messages.composer.storyboardSummary, {
              count: shots.length,
              sec: estimatedTotalSec.toFixed(1),
            })}
          </span>
        </div>
        <button
          type="button"
          className={styles.exitBtn}
          onClick={exitStoryboard}
        >
          {messages.composer.switchToSingleShot}
        </button>
      </div>

      <div className={styles.shotList}>
        {shots.map((shot, idx) => {
          const reqSec = resolveShotDurationSec(shot, defaultDurationSec);
          const nativeFrames = durationToNativeFrames(reqSec);
          const actualSec = nativeFrames / NATIVE_FPS;
          const outFrames = Math.round(actualSec * outputFps);
          const explicitDur =
            typeof shot.duration_sec === "number" && Number.isFinite(shot.duration_sec) && shot.duration_sec > 0
              ? shot.duration_sec
              : typeof shot.frames === "number" && Number.isFinite(shot.frames) && shot.frames > 0
                ? Math.round((shot.frames / NATIVE_FPS) * 10) / 10
                : null;
          const durVal =
            durDrafts[idx] !== undefined
              ? durDrafts[idx]
              : explicitDur !== null
                ? formatDurationInput(explicitDur)
                : "";
          return (
            <div key={idx} className={styles.shotCard}>
              <div className={styles.shotHead}>
                <span className={styles.shotTag}>
                  S{idx + 1} · {actualSec.toFixed(1)}s ({outFrames}f)
                </span>
                <div className={styles.shotControls}>
                  <Button
                    variant="ghost"
                    size="xs"
                    iconOnly
                    disabled={idx === 0}
                    onClick={() => moveShot(idx, -1)}
                    aria-label={messages.composer.moveShotUp}
                    title={messages.composer.moveShotUp}
                  >
                    <IconChevronUp size={12} />
                  </Button>
                  <Button
                    variant="ghost"
                    size="xs"
                    iconOnly
                    disabled={idx === shots.length - 1}
                    onClick={() => moveShot(idx, 1)}
                    aria-label={messages.composer.moveShotDown}
                    title={messages.composer.moveShotDown}
                  >
                    <IconChevronDown size={12} />
                  </Button>
                  <Button
                    variant="ghost"
                    size="xs"
                    iconOnly
                    onClick={() => removeShot(idx)}
                    aria-label={messages.composer.removeShot}
                    title={messages.composer.removeShot}
                  >
                    <IconClose size={12} />
                  </Button>
                </div>
              </div>

              <Textarea
                rows={3}
                className={styles.shotTextarea}
                placeholder={field.placeholder || messages.composer.shotPromptPlaceholder}
                value={shot.prompt ?? ""}
                onChange={(e) => updateShot(idx, { prompt: e.target.value })}
                onKeyDown={(e) => {
                  if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && canQuickGenerate) {
                    e.preventDefault();
                    onGenerate();
                  }
                }}
              />

              <div className={styles.shotMetaRow}>
                <label className={styles.miniField}>
                  <span>{messages.composer.shotDuration}</span>
                  <Input
                    mono
                    inputMode="decimal"
                    className={styles.miniInput}
                    placeholder={String(defaultDurationSec)}
                    value={durVal}
                    onChange={(e) => {
                      const raw = e.target.value.replace(/[^\d.]/g, "");
                      setDurDrafts((prev) => ({ ...prev, [idx]: raw }));
                      if (raw === "") {
                        updateShot(idx, { duration_sec: null });
                        return;
                      }
                      const num = Number(raw);
                      if (Number.isFinite(num) && num > 0) {
                        updateShot(idx, { duration_sec: num });
                      }
                    }}
                    onBlur={() => {
                      setDurDrafts((prev) => {
                        if (!(idx in prev)) return prev;
                        const next = { ...prev };
                        delete next[idx];
                        return next;
                      });
                    }}
                  />
                </label>
                <label className={styles.miniField}>
                  <span>{messages.composer.shotSeed}</span>
                  <Input
                    mono
                    inputMode="numeric"
                    className={styles.miniInput}
                    placeholder={messages.common.random}
                    value={shot.seed === null || shot.seed === undefined ? "" : String(shot.seed)}
                    onChange={(e) => {
                      const cleaned = e.target.value.replace(/[^\d]/g, "");
                      updateShot(idx, {
                        seed: cleaned === "" ? null : Number(cleaned),
                      });
                    }}
                  />
                </label>
              </div>
            </div>
          );
        })}
      </div>

      <Button
        variant="secondary"
        size="sm"
        fullWidth
        disabled={shots.length >= maxShots}
        onClick={() =>
          onChange([
            ...shots,
            { prompt: "", duration_sec: defaultDurationSec, seed: null },
          ])
        }
      >
        <IconPlus size={13} />
        <span>
          {fmt(messages.composer.addShot, {
            count: shots.length,
            max: maxShots,
          })}
        </span>
      </Button>
    </div>
  );
}
