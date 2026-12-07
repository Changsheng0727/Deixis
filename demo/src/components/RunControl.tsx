import { useI18n } from "../app/i18n";
import { useModel } from "../model/provider";
import { GhostButton, PrimaryButton } from "./controls";

/** Start lets Deixis call a model; Stop cancels the request in flight and halts play. */
export function RunControl() {
  const { t } = useI18n();
  const { active, start, stop, idleStopped } = useModel();
  return (
    <div className="flex flex-wrap items-center gap-2">
      {active ? (
        <GhostButton onClick={stop}>
          <span className="inline-flex items-center gap-2">
            <span aria-hidden="true" className="deixis-live size-2 rounded-full bg-accent" />
            {t("run.stop")}
          </span>
        </GhostButton>
      ) : (
        <PrimaryButton onClick={start}>
          <span aria-hidden="true" className="size-2 rounded-full bg-accent" />
          {t("run.start")}
        </PrimaryButton>
      )}
      {!active && idleStopped ? <span className="text-xs text-muted">{t("run.idle")}</span> : null}
    </div>
  );
}
