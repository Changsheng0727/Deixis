import imported from "./data/instructions.json";
import tableJson from "./data/template-table.json";

export type Locale = "en" | "tr" | "de" | "ja" | "ko" | "zh";
export type GameId = "fourrow" | "sticks" | "three" | "mines";
export type Family =
  | "point_col"
  | "point_cell_empty"
  | "point_cell_disc"
  | "box_line"
  | "point_stick"
  | "point_row"
  | "box_row"
  | "point_mark"
  | "point_cell"
  | "point_number"
  | "point_restart"
  | "point_counter"
  | "box_block"
  | "absent_flag"
  | "play_safe"
  | "play_mine";

export interface Fields {
  col?: number;
  row?: number;
  stick?: number;
  player?: number;
  cell?: number;
  n?: number;
}

type Values = Record<string, string | number>;

interface Tables {
  note: string;
  locales: Locale[];
  ord_rows: Record<Locale, string[]>;
  ord_sticks: Record<Locale, string[]>;
  colors: Record<Locale, Record<string, string>>;
  marks: Record<string, string>;
  cells: Record<Locale, string[]>;
  templates: Record<GameId, Record<Family, Record<Locale, string[]>>>;
  play: Record<Locale, string[]>;
}

const data = imported as unknown as Tables;

export function fields(lang: Locale, options: Fields = {}): Values {
  const { col = 0, row = 0, stick = 0, player = 1, cell = 0, n = 0 } = options;
  return {
    col,
    row,
    stick,
    n,
    ord_row: row ? data.ord_rows[lang][row - 1] : "",
    ord_stick: stick ? data.ord_sticks[lang][stick - 1] : "",
    color: data.colors[lang][String(player)],
    mark: data.marks[String(player)],
    cell: cell ? data.cells[lang][cell - 1] : "",
  };
}

/**
 * German row ordinals are stored in the form that follows "die" ("die erste Reihe"). After "in der" the
 * row is dative and the ordinal takes an n ("in der ersten Reihe"); the bench templates do not say so.
 */
const DATIVE_ROW = /in der \{ord_row\}/g;

export function format(template: string, values: Values): string {
  const dative = template.replace(DATIVE_ROW, () => `in der ${String(values.ord_row)}n`);
  return dative.replace(/\{(\w+)\}/g, (_match, key: string) => {
    if (!(key in values)) throw new Error(`instruction placeholder {${key}} has no value`);
    return String(values[key]);
  });
}

function choose(random: () => number, rows: string[]): string {
  return rows[Math.min(rows.length - 1, Math.floor(random() * rows.length))];
}

export function pick(random: () => number, game: GameId, family: Family, lang: Locale, options: Fields = {}): string {
  const templates = data.templates[game]?.[family]?.[lang];
  if (!templates) throw new Error(`no ${family} templates for ${game} in ${lang}`);
  return format(choose(random, templates), fields(lang, options));
}

interface TemplateStat {
  template: string;
  accuracy: number;
  n: number;
}

const table = tableJson as unknown as {
  games: Record<string, Record<string, Record<string, TemplateStat[]>>>;
};

/** The eval's best-scoring template of a family for a locale (template-table.json). */
export function bestTemplate(game: GameId, family: Family, lang: Locale): string {
  const ranked = table.games[game]?.[lang]?.[family];
  if (ranked && ranked.length > 0) return ranked[0].template;
  const templates = data.templates[game]?.[family]?.[lang];
  if (!templates) throw new Error(`no ${family} templates for ${game} in ${lang}`);
  return templates[0];
}

/** The move instruction: always the best-scoring template that names the element. */
export function pickBest(game: GameId, family: Family, lang: Locale, options: Fields = {}): string {
  return format(bestTemplate(game, family, lang), fields(lang, options));
}
