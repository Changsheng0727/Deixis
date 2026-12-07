import { useModel, type ModelId } from "../model/provider";
import { useI18n } from "../app/i18n";
import { SegmentedControl } from "./controls";

export function ModelControl({ compact = false }: { compact?: boolean }) {
  const { model, setModel } = useModel();
  const { t } = useI18n();
  return (
    <SegmentedControl
      label={t("model.label")}
      value={model}
      onChange={setModel}
      options={[
        // Narrow screens drop the shared "Deixis-" so the header fits one row.
        { value: "deixis-0.8b" as ModelId, label: <><span className={compact ? "max-sm:hidden" : ""}>Deixis-</span>0.8B</> },
        { value: "deixis-4b" as ModelId, label: <><span className={compact ? "max-sm:hidden" : ""}>Deixis-</span>4B</> },
      ]}
    />
  );
}
