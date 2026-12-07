import type { GameId, Locale } from "../instructions";

/** against: the person plays Deixis (the solver picks Deixis's moves, Deixis clicks them). guide: the person plays a bot and Deixis points at the solver's best move for the person. */
export type Mode = "against" | "guide";
/** Bot strength in guide mode: easy plays random legal moves, medium mixes in the solver, hard is the exact solver. */
export type Level = "easy" | "medium" | "hard";
/** Who moves first: the person, or the other side (Deixis or the bot). */
export type First = "person" | "other";

/** How often the medium bot plays a random legal move in place of the solver's. */
export const MEDIUM_RANDOM = 0.3;

export function botPlaysRandom(level: Level, random: () => number): boolean {
  return level === "easy" || (level === "medium" && random() < MEDIUM_RANDOM);
}

export function randomOf<T>(items: T[], random: () => number): T {
  return items[Math.min(items.length - 1, Math.floor(random() * items.length))];
}

/** One Deixis ask: the localized instruction naming the move and the element id whose click performs it. */
export interface Ask {
  instruction: string;
  targetId: string;
}

export interface Driver {
  readonly game: GameId;
  /** Position object handed to the bench page renderer. */
  position(): unknown;
  over(): boolean;
  /** True while the person may move (their turn, game running). */
  personTurn(): boolean;
  /** Apply a click on a deixis-id by the person; true when the move was legal and applied. */
  personClick(id: string): boolean;
  /** Deixis's turn: stash the engine move and return the instruction naming it. */
  engineAsk(lang: Locale): Promise<Ask>;
  /** Apply the stashed engine move (computed now when none is stashed); returns its target id. */
  applyEngine(): Promise<string>;
  /** Guidance for the person's turn: the engine's best move for the person, instruction naming it. */
  guideAsk(lang: Locale): Promise<Ask>;
  /** The bot's move at `level` (the other side); returns its target id. */
  botMove(level: Level, random?: () => number): Promise<string>;
}

export function cellOf(id: string, prefix: string): [number, number] | null {
  const match = id.match(new RegExp(`^${prefix}_(\\d+)_(\\d+)$`));
  if (!match) return null;
  return [Number(match[1]), Number(match[2])];
}
