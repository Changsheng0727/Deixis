import { spawnSync } from "node:child_process";
import { describe, expect, test } from "vitest";
import raw from "../src/data/instructions.json";
import tableRaw from "../src/data/template-table.json";
import { bestTemplate, fields, format, pick, type GameId, type Locale, type Family } from "../src/instructions";

interface Tables {
  note: string;
  locales: Locale[];
  play: Record<Locale, string[]>;
  templates: Record<GameId, Record<Family, Record<Locale, string[]>>>;
}

const data = raw as unknown as Tables;

const LOCALES: Locale[] = ["en", "tr", "de", "ja", "ko", "zh"];
const first = () => 0;
const ALL_FIELDS = { col: 7, row: 16, stick: 7, player: 2, cell: 9, n: 8 };

describe("instruction export", () => {
  test("keeps the machine-written note and the six locales", () => {
    expect(data.note).toMatch(/machine-written/);
    expect(data.locales).toEqual(LOCALES);
  });

  test("every template of every family fills its placeholders in every locale", () => {
    let count = 0;
    for (const game of Object.keys(data.templates) as GameId[]) {
      for (const [family, byLocale] of Object.entries(data.templates[game])) {
        expect(family).toBeTruthy();
        expect(Object.keys(byLocale).sort()).toEqual([...LOCALES].sort());
        for (const lang of LOCALES) {
          expect(byLocale[lang].length).toBeGreaterThan(0);
          for (const template of byLocale[lang]) {
            const text = format(template, fields(lang, ALL_FIELDS));
            expect(text).not.toMatch(/[{}]/);
            count += 1;
          }
        }
      }
    }
    expect(count).toBe(397);
  });

  test("play prompts exist in every locale", () => {
    for (const lang of LOCALES) {
      expect(data.play[lang].length).toBe(6);
      for (const prompt of data.play[lang]) expect(prompt).toMatch(/\S/);
    }
  });

  test("the template table ranks the move families in every locale", () => {
    const table = tableRaw as unknown as {
      runs: string[];
      games: Record<string, Record<string, Record<string, { template: string; accuracy: number; n: number }[]>>>;
    };
    expect(table.runs.length).toBeGreaterThan(0);
    const moveFamily: Record<GameId, Family> = {
      fourrow: "point_col",
      sticks: "point_stick",
      three: "point_cell_empty",
      mines: "point_cell",
    };
    for (const game of Object.keys(moveFamily) as GameId[]) {
      for (const lang of LOCALES) {
        const ranked = table.games[game]?.[lang]?.[moveFamily[game]];
        expect(ranked?.length, `${game}/${lang}/${moveFamily[game]}`).toBeGreaterThan(0);
        const best = bestTemplate(game, moveFamily[game], lang);
        expect(ranked![0].template).toBe(best);
        expect(format(best, fields(lang, ALL_FIELDS))).not.toMatch(/[{}]/);
        // The table stays sorted best first.
        for (let index = 1; index < ranked!.length; index += 1) {
          expect(ranked![index - 1].accuracy).toBeGreaterThanOrEqual(ranked![index].accuracy);
        }
      }
    }
  });

  test("placeholder values match the Python tables", () => {
    expect(fields("en", { row: 2, stick: 3, player: 1, cell: 1 })).toMatchObject({
      ord_row: "second",
      ord_stick: "third",
      color: "red",
      mark: "X",
      cell: "top-left",
    });
    expect(fields("tr", { row: 1, player: 2 })).toMatchObject({ ord_row: "birinci", color: "sarı", mark: "O" });
    expect(fields("de", { row: 3, stick: 2 })).toMatchObject({ ord_row: "dritte", ord_stick: "zweiten" });
    expect(fields("ja", { cell: 3 })).toMatchObject({ cell: "右上" });
    expect(fields("en", { col: 7, row: 16 })).toMatchObject({ col: 7, ord_row: "sixteenth", ord_stick: "" });
  });

  test("templates render like the bench generator", () => {
    expect(pick(first, "fourrow", "point_col", "en", { col: 4 })).toBe("Drop a disc in column 4");
    expect(pick(first, "sticks", "point_stick", "tr", { row: 2, stick: 1 })).toBe("ikinci sıradaki birinci çubuğa tıkla");
    expect(pick(first, "three", "point_cell_empty", "de", { row: 3, col: 1 })).toBe("Klick die leere Zelle in Reihe 3, Spalte 1");
    expect(pick(first, "mines", "play_safe", "en")).toBe("Reveal a cell that is certainly safe");
    expect(pick(() => 0.99, "mines", "point_number", "zh", { n: 4 })).toBe("显示4的格子");
    expect(format("{col}.{row}", fields("en", { col: 2, row: 3 }))).toBe("2.3");
    expect(() => format("{missing}", {})).toThrow(/missing/);
  });

  test("committed JSON equals a fresh export from bench/games/instructions.py", () => {
    const script = new URL("../scripts/export_instructions.py", import.meta.url);
    const run = spawnSync("python3", [script.pathname, "--check"], { encoding: "utf8", cwd: new URL("..", import.meta.url) });
    if ((run.error as NodeJS.ErrnoException | undefined)?.code === "ENOENT") {
      console.log("python3 not found: export sync check skipped");
      return;
    }
    console.log((run.stdout + run.stderr).trim());
    expect(run.status).toBe(0);
  });

  test("puts the German row ordinal in the dative after \"in der\"", () => {
    const values = (row: number) => fields("de", { row, stick: 2 });
    expect(format("Wähl den {ord_stick} Stab in der {ord_row} Reihe", values(1))).toBe("Wähl den zweiten Stab in der ersten Reihe");
    expect(format("Wähl den {ord_stick} Stab in der {ord_row} Reihe", values(3))).toBe("Wähl den zweiten Stab in der dritten Reihe");
    expect(format("Wähl alle Stäbe in der {ord_row} Reihe aus", values(4))).toBe("Wähl alle Stäbe in der vierten Reihe aus");
    expect(format("Wähl die Fahne in der {ord_row} Reihe", values(2))).toBe("Wähl die Fahne in der zweiten Reihe");
    // After "die" the stored form is right and stays.
    expect(format("Wähl die {ord_row} Reihe", values(1))).toBe("Wähl die erste Reihe");
  });
});
