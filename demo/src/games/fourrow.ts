import { pickBest } from "../instructions";
import type { Locale } from "../instructions";
import type { FourrowSolver } from "../engine/fourrow";
import { botPlaysRandom, randomOf, type Ask, type Driver, type First, type Level } from "./driver";

function colOf(id: string): number | null {
  const match = id.match(/^fourrow_col_(\d+)$/);
  return match ? Number(match[1]) : null;
}

const COLS = 7;
const ROWS = 6;
const HUMAN = 1;
const ENGINE = 2;

export interface FourrowPosition {
  grid: number[][];
  turn: number;
  win: { player: number; line: [number, number][] } | null;
  last: [number, number] | null;
  moves: number;
}

function emptyPosition(): FourrowPosition {
  return {
    grid: Array.from({ length: ROWS }, () => Array<number>(COLS).fill(0)),
    turn: HUMAN,
    win: null,
    last: null,
    moves: 0,
  };
}

function dropRow(grid: number[][], col: number): number {
  for (let row = 0; row < ROWS; row += 1) {
    if (grid[row][col] === 0) return row;
  }
  return -1;
}

const DIRECTIONS: [number, number][] = [
  [1, 0],
  [0, 1],
  [1, 1],
  [1, -1],
];

function winningLine(grid: number[][], col: number, row: number, player: number): [number, number][] | null {
  for (const [dc, dr] of DIRECTIONS) {
    const line: [number, number][] = [[col, row]];
    for (const sign of [1, -1]) {
      let c = col + dc * sign;
      let r = row + dr * sign;
      while (c >= 0 && c < COLS && r >= 0 && r < ROWS && grid[r][c] === player) {
        line.push([c, r]);
        c += dc * sign;
        r += dr * sign;
      }
    }
    if (line.length >= 4) return line;
  }
  return null;
}

export class FourrowDriver implements Driver {
  readonly game = "fourrow" as const;
  private pos = emptyPosition();
  private engineCol: number | null = null;

  constructor(
    private solver: FourrowSolver,
    first: First = "person",
  ) {
    if (first === "other") this.pos.turn = ENGINE;
  }

  position(): unknown {
    return this.pos;
  }

  over(): boolean {
    return this.pos.win !== null || this.pos.moves >= COLS * ROWS;
  }

  personClick(id: string): boolean {
    const col = colOf(id);
    if (col === null || this.over() || this.pos.turn !== HUMAN) return false;
    return this.play(col - 1, HUMAN);
  }

  personTurn(): boolean {
    return !this.over() && this.pos.turn === HUMAN;
  }

  private play(col: number, player: number): boolean {
    const row = dropRow(this.pos.grid, col);
    if (row === -1) return false;
    this.pos.grid[row][col] = player;
    this.pos.last = [col, row];
    this.pos.moves += 1;
    const line = winningLine(this.pos.grid, col, row, player);
    if (line) this.pos.win = { player, line };
    this.pos.turn = player === HUMAN ? ENGINE : HUMAN;
    return true;
  }

  private async scores(): Promise<(number | null)[]> {
    return this.solver.scores({ grid: this.pos.grid, turn: this.pos.turn });
  }

  private bestOf(scores: (number | null)[]): number {
    let best = -1;
    scores.forEach((score, col) => {
      if (score !== null && (best === -1 || score > (scores[best] as number))) best = col;
    });
    return best;
  }

  async engineAsk(lang: Locale): Promise<Ask> {
    const scores = await this.scores();
    this.engineCol = this.bestOf(scores);
    return {
      instruction: pickBest("fourrow", "point_col", lang, { col: this.engineCol + 1 }),
      targetId: `fourrow_col_${this.engineCol + 1}`,
    };
  }

  async applyEngine(): Promise<string> {
    if (this.engineCol === null) {
      this.engineCol = this.bestOf(await this.scores());
    }
    const col = this.engineCol;
    this.play(col, ENGINE);
    this.engineCol = null;
    return `fourrow_col_${col + 1}`;
  }

  async botMove(level: Level, random: () => number = Math.random): Promise<string> {
    if (!botPlaysRandom(level, random)) return this.applyEngine();
    const open = Array.from({ length: COLS }, (_, col) => col).filter((col) => dropRow(this.pos.grid, col) !== -1);
    const col = randomOf(open, random);
    this.play(col, ENGINE);
    this.engineCol = null;
    return `fourrow_col_${col + 1}`;
  }

  async guideAsk(lang: Locale): Promise<Ask> {
    const best = this.bestOf(await this.scores());
    if (best === -1) throw new Error("no engine move in a finished position");
    return {
      instruction: pickBest("fourrow", "point_col", lang, { col: best + 1 }),
      targetId: `fourrow_col_${best + 1}`,
    };
  }
}
