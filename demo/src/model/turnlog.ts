/** Per-turn record of every Deixis request, read by the e2e script. */

import type { BoxPx, ImageSize } from "./hit";
import type { Point } from "./parser";

export interface TurnRecord {
  page: string;
  mode: string;
  model: string;
  instruction: string;
  raw: string;
  answer: unknown;
  hit: boolean | null;
  latencyMs: number;
  /** The try that hit (1 to 3), null when the solver's move stood. */
  hitOn?: number | null;
  tries?: number;
  error?: string;
  /** Why an against turn was not a hit (miss, timeout, failed request and so on). */
  reason?: string;
  /** What the turn was checked against: the engine's move and its box in stage pixels. */
  targetId?: string;
  targetBox?: BoxPx | null;
  /** The frame the model saw and where its answer point lands on it, in stage pixels. */
  frameSize?: ImageSize;
  point?: Point | null;
  /** The element under the answer point (the one clicked in against mode). */
  elementAt?: string | null;
}

declare global {
  interface Window {
    __deixisTurns?: TurnRecord[];
  }
}

export function recordTurn(record: TurnRecord): void {
  const turns = (window.__deixisTurns ??= []);
  turns.push(record);
  if (turns.length > 1000) turns.splice(0, turns.length - 1000);
}
