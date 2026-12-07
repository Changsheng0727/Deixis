import { pickBest } from "../instructions";
import type { Locale } from "../instructions";
import { stickMove, type StickMove } from "../engine/sticks";
import { botPlaysRandom, cellOf, randomOf, type Ask, type Driver, type First, type Level } from "./driver";

const HUMAN = 1;
const ENGINE = 2;

export interface SticksPosition {
  rows: number[];
  turn: number;
  moves: number;
  winner: number;
}

/** Stick i (1-based, left to right) in a row of n takes n - i + 1 sticks. */
export function takeOf(rows: number[], row: number, stick: number): number {
  return rows[row] - stick + 1;
}

/** The stick to click (1-based) for a [row, take] engine move. */
export function stickOf(rows: number[], move: StickMove): [row: number, stick: number] {
  return [move[0], rows[move[0]] - move[1] + 1];
}

export class SticksDriver implements Driver {
  readonly game = "sticks" as const;
  private pos: SticksPosition = { rows: [1, 3, 5, 7], turn: HUMAN, moves: 0, winner: 0 };
  private engineMove: StickMove | null = null;

  constructor(first: First = "person") {
    if (first === "other") this.pos.turn = ENGINE;
  }

  position(): unknown {
    return this.pos;
  }

  over(): boolean {
    return this.pos.winner !== 0;
  }

  personClick(id: string): boolean {
    const cell = cellOf(id, "sticks_stick");
    if (!cell || this.over() || this.pos.turn !== HUMAN) return false;
    return this.play(cell[0] - 1, cell[1], HUMAN);
  }

  personTurn(): boolean {
    return !this.over() && this.pos.turn === HUMAN;
  }

  private play(row: number, stick: number, player: number): boolean {
    const take = takeOf(this.pos.rows, row, stick);
    if (take < 1 || this.pos.rows[row] < stick) return false;
    this.pos.rows[row] -= take;
    this.pos.moves += 1;
    if (this.pos.rows.every((n) => n === 0)) this.pos.winner = player;
    this.pos.turn = player === HUMAN ? ENGINE : HUMAN;
    return true;
  }

  private engineTarget(): { move: StickMove; row: number; stick: number } {
    const move = stickMove(this.pos.rows);
    if (!move) throw new Error("no engine move in a finished position");
    const [row, stick] = stickOf(this.pos.rows, move);
    return { move, row, stick };
  }

  async engineAsk(lang: Locale): Promise<Ask> {
    const { move, row, stick } = this.engineTarget();
    this.engineMove = move;
    return {
      instruction: pickBest("sticks", "point_stick", lang, { row: row + 1, stick }),
      targetId: `sticks_stick_${row + 1}_${stick}`,
    };
  }

  async applyEngine(): Promise<string> {
    const move = this.engineMove ?? this.engineTarget().move;
    const [row, stick] = stickOf(this.pos.rows, move);
    this.play(row, stick, ENGINE);
    this.engineMove = null;
    return `sticks_stick_${row + 1}_${stick}`;
  }

  async botMove(level: Level, random: () => number = Math.random): Promise<string> {
    if (!botPlaysRandom(level, random)) return this.applyEngine();
    const moves: [number, number][] = [];
    this.pos.rows.forEach((count, row) => {
      for (let stick = 1; stick <= count; stick += 1) moves.push([row, stick]);
    });
    const [row, stick] = randomOf(moves, random);
    this.play(row, stick, ENGINE);
    this.engineMove = null;
    return `sticks_stick_${row + 1}_${stick}`;
  }

  async guideAsk(lang: Locale): Promise<Ask> {
    const { row, stick } = this.engineTarget();
    return {
      instruction: pickBest("sticks", "point_stick", lang, { row: row + 1, stick }),
      targetId: `sticks_stick_${row + 1}_${stick}`,
    };
  }
}
