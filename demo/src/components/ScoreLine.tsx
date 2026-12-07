import { useI18n } from "../app/i18n";
import type { TryScore } from "../model/attempts";

/** Hits on try 1 to 5, and turns where every try failed. */
export function ScoreLine({ score }: { score: TryScore }) {
  const { t } = useI18n();
  const items: [string, number][] = [
    ...score.tries.map((value, index): [string, number] => [t("result.try", { n: index + 1 }), value]),
    [t("score.failed"), score.failed],
  ];
  return (
    <dl className="flex flex-wrap items-center gap-x-4 gap-y-1">
      {items.map(([label, value]) => (
        <div key={label} className="flex items-baseline gap-1.5">
          <dt className="font-mono text-[11px] uppercase tracking-[0.08em] text-muted">{label}</dt>
          <dd className="text-lg font-medium text-ink tabular-nums">{value}</dd>
        </div>
      ))}
    </dl>
  );
}
