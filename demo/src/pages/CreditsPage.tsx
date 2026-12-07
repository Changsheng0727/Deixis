import type { ReactNode } from "react";
import { useI18n } from "../app/i18n";

interface EngineCredit {
  game: string;
  engine: string;
  author: string;
  url: string | null;
  license: string;
}

const ENGINES: EngineCredit[] = [
  {
    game: "Fourfall",
    engine: "connect-four-ai-wasm",
    author: "benjaminrall",
    url: "https://github.com/benjaminrall/connect-four-ai",
    license: "MIT",
  },
  {
    game: "Stickrows",
    engine: "NimGame-AI",
    author: "Nim Game AI Contributors",
    url: null,
    license: "MIT",
  },
  {
    game: "Threefold",
    engine: "headless-tictactoe",
    author: "Abdullah Dewan",
    url: "https://github.com/dewanlab/headless-tictactoe",
    license: "MIT",
  },
  {
    game: "Minefield",
    engine: "minesweeper-probability-solver",
    author: "aijobclub",
    url: "https://github.com/aijobclub/minesweeper-solver",
    license: "MIT",
  },
];

const FONTS: { name: string; author: string; url: string; license: string }[] = [
  {
    name: "Archivo",
    author: "Omnibus-Type",
    url: "https://github.com/Omnibus-Type/Archivo",
    license: "OFL 1.1",
  },
  {
    name: "Inter",
    author: "Rasmus Andersson",
    url: "https://github.com/rsms/inter",
    license: "OFL 1.1",
  },
  {
    name: "Geist Mono",
    author: "Vercel",
    url: "https://github.com/vercel/geist-font",
    license: "OFL 1.1",
  },
];

// Under the sm breakpoint each row stacks and every cell shows its column
// label, so the table fits a 390 px phone without clipping.
function Field({ label, className = "", children }: { label: string; className?: string; children: ReactNode }) {
  return (
    <td className={`block px-4 py-1 sm:table-cell sm:py-2.5 ${className}`}>
      <span className="mr-3 inline-block w-14 text-xs uppercase tracking-wide text-muted sm:hidden">{label}</span>
      {children}
    </td>
  );
}

const ROW = "block border-b border-line py-1 last:border-0 sm:table-row sm:py-0";
const CELL = "block px-4 py-1 sm:table-cell sm:py-2.5";

export function CreditsPage() {
  const { t } = useI18n();
  return (
    <div className="mx-auto max-w-3xl">
      <h1 className="font-display text-4xl font-semibold tracking-[-0.02em] text-ink [font-stretch:125%]">{t("credits.title")}</h1>

      <h2 className="mt-10 font-mono text-xs uppercase tracking-[0.12em] text-muted">{t("credits.games")}</h2>
      <div className="mt-3 overflow-hidden rounded-2xl border border-line">
        <table className="w-full border-collapse bg-wash text-left text-sm">
          <thead className="hidden sm:table-header-group">
            <tr className="border-b border-line font-mono text-[11px] uppercase tracking-[0.08em] text-muted">
              <th className="px-4 py-2.5 font-semibold">{t("credits.game")}</th>
              <th className="px-4 py-2.5 font-semibold">{t("credits.engine")}</th>
              <th className="px-4 py-2.5 font-semibold">{t("credits.author")}</th>
              <th className="px-4 py-2.5 font-semibold">{t("credits.license")}</th>
            </tr>
          </thead>
          <tbody>
            {ENGINES.map((row) => (
              <tr key={row.game} className={ROW}>
                <td className={`${CELL} font-medium text-ink`}>{row.game}</td>
                <Field label={t("credits.engine")}>
                  {row.url ? (
                    <a href={row.url} target="_blank" rel="noreferrer" className="font-mono text-xs text-ink underline decoration-muted/50 underline-offset-2 hover:decoration-ink">
                      {row.engine}
                    </a>
                  ) : (
                    <span className="font-mono text-xs text-ink">{row.engine}</span>
                  )}
                </Field>
                <Field label={t("credits.author")} className="text-muted">
                  {row.author}
                </Field>
                <Field label={t("credits.license")} className="text-muted">
                  {row.license}
                </Field>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h2 className="mt-10 font-mono text-xs uppercase tracking-[0.12em] text-muted">{t("credits.fonts")}</h2>
      <div className="mt-3 overflow-hidden rounded-2xl border border-line">
        <table className="w-full border-collapse bg-wash text-left text-sm">
          <tbody>
            {FONTS.map((row) => (
              <tr key={row.name} className="border-b border-line last:border-0">
                <td className="px-4 py-2.5 font-medium text-ink">{row.name}</td>
                <td className="px-4 py-2.5">
                  <a href={row.url} target="_blank" rel="noreferrer" className="text-ink underline decoration-muted/50 underline-offset-2 hover:decoration-ink">
                    {row.author}
                  </a>
                </td>
                <td className="px-4 py-2.5 text-muted">{row.license}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
