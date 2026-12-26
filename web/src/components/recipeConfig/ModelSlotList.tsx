import type { LoraEntry, ModelFieldSpec, ScannedModels } from "../../client";
import { useI18n } from "../../i18n";
import { Button, IconPlus, IconTrash, NumberField, Select } from "../../ui";
import styles from "../RecipeConfigModal.module.scss";

export interface ModelSlotListProps {
  recipeId: string;
  schema: ModelFieldSpec[];
  models: Record<string, unknown>;
  scanned: ScannedModels | null;
  onChangeSlot: (key: string, value: unknown) => void;
}

export function ModelSlotList({
  recipeId,
  schema,
  models,
  scanned,
  onChangeSlot,
}: ModelSlotListProps) {
  const { messages, modelSlotLabel } = useI18n();

  return (
    <>
      {schema.map((slot) => {
        const candidates = scanned?.categories?.[slot.category] ?? [];
        const slotTitle = modelSlotLabel(recipeId, slot);

        if (slot.kind === "lora_list") {
          const list = Array.isArray(models[slot.key])
            ? (models[slot.key] as LoraEntry[])
            : [];
          return (
            <div key={slot.key} className={styles.field}>
              <div className={styles.fieldHead}>
                <span className={styles.label}>
                  {slotTitle} ({list.length})
                </span>
                <Button
                  variant="secondary"
                  size="xs"
                  onClick={() =>
                    onChangeSlot(slot.key, [...list, { path: candidates[0] || "", strength: 0.5 }])
                  }
                >
                  <IconPlus size={12} />
                  <span>{messages.configModal.addLora}</span>
                </Button>
              </div>
              {list.length === 0 ? (
                <div className={styles.emptyLora}>{messages.configModal.noLoras}</div>
              ) : (
                <div className={styles.loraList}>
                  {list.map((item, idx) => {
                    const pathOpts = [
                      ...(item.path && !candidates.includes(item.path)
                        ? [{ value: item.path, label: item.path }]
                        : []),
                      ...candidates.map((c) => ({ value: c, label: c })),
                    ];
                    return (
                      <div key={idx} className={styles.loraRow}>
                        <Select
                          mono
                          value={item.path || ""}
                          options={pathOpts}
                          placeholder={messages.configModal.selectLora}
                          onChange={(nextPath) =>
                            onChangeSlot(
                              slot.key,
                              list.map((it, i) => (i === idx ? { ...it, path: nextPath } : it)),
                            )
                          }
                        />
                        <NumberField
                          value={item.strength}
                          defaultValue={0.5}
                          min={-2}
                          max={2}
                          step={0.05}
                          ariaLabel={messages.configModal.loraStrength}
                          onChange={(strength) =>
                            onChangeSlot(
                              slot.key,
                              list.map((it, i) => (i === idx ? { ...it, strength } : it)),
                            )
                          }
                        />
                        <Button
                          variant="ghostDanger"
                          size="xs"
                          iconOnly
                          onClick={() =>
                            onChangeSlot(
                              slot.key,
                              list.filter((_, i) => i !== idx),
                            )
                          }
                          title={messages.common.remove}
                          aria-label={messages.common.remove}
                        >
                          <IconTrash size={14} />
                        </Button>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          );
        }

        const currentVal =
          typeof models[slot.key] === "string" ? (models[slot.key] as string) : "";
        const options = [
          ...(currentVal && !candidates.includes(currentVal)
            ? [{ value: currentVal, label: currentVal }]
            : []),
          ...candidates.map((c) => ({ value: c, label: c })),
        ];

        return (
          <div key={slot.key} className={styles.field}>
            <label className={styles.label} htmlFor={`model-slot-${slot.key}`}>
              {slotTitle}
              {slot.required && <span className={styles.req}>*</span>}
            </label>
            <Select
              id={`model-slot-${slot.key}`}
              mono
              value={currentVal}
              options={options}
              placeholder={messages.configModal.selectWeight}
              onChange={(next) => onChangeSlot(slot.key, next)}
            />
          </div>
        );
      })}
    </>
  );
}
