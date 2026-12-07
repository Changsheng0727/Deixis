import { pickBest } from "../instructions";
import type { Locale } from "../instructions";
import { threeScores } from "../engine/three";
import { botPlaysRandom, cellOf, randomOf, type Ask, type Driver, type First, type Level } from "./driver";

const HUMAN = 1;
const ENGINE = 2;

const LINES: [number, number][][] = [
  [
    [0, 0],
    [0, 1],
    [0, 2],
  ],
  [
    [1, 0],
    [1, 1],
    [1, 2],
  ],
  [
    [2, 0],
    [2, 1],
    [2, 2],
  ],
  [
    [0, 0],
    [1, 0],
    [2, 0],
  ],
  [
    [0, 1],
    [1, 1],
    [2, 1],
  ],
  [
    [0, 2],
    [1, 2],
    [2, 2],
  ],
  [
    [0, 0],
    [1, 1],
    [2, 2],
  ],
  [
    [0, 2],
    [1, 1],
    [2, 0],
  ],
];

export interface ThreePosition {
  grid: number[][];
  turn: number;
  win: { player: number; line: [number, number][] } | null;
  moves: number;
}

function emptyPosition(): ThreePosition {
  return { grid: [[0, 0, 0], [0, 0, 0], [0, 0, 0]], turn: HUMAN, win: null, moves: 0 };
}

function winLine(grid: number[][], player: number): [number, number][] | null {
  for (const line of LINES) {
    if (line.every(([r, c]) => grid[r][c] === player)) return line;
  }
  return null;
}

/** Instruction fields of an empty cell; `cell` is the bench's name index (row-major, 1-based). */
function askFields(row: number, col: number) {
  return { row: row + 1, col: col + 1, cell: row * 3 + col + 1 };
}

export class ThreeDriver implements Driver {
  readonly game = "three" as const;
  private pos = emptyPosition();
  private engineCell: [number, number] | null = null;

  constructor(private first: First = "person") {
    if (first === "other") this.pos.turn = ENGINE;
  }

  position(): unknown {
    return this.pos;
  }

  over(): boolean {
    return this.pos.win !== null || this.pos.moves >= 9;
  }

  personClick(id: string): boolean {
    const cell = cellOf(id, "three_cell");
    if (!cell || this.over() || this.pos.turn !== HUMAN) return false;
    return this.play(cell[0] - 1, cell[1] - 1, HUMAN);
  }

  personTurn(): boolean {
    return !this.over() && this.pos.turn === HUMAN;
  }

  private play(row: number, col: number, player: number): boolean {
    if (this.pos.grid[row][col] !== 0) return false;
    this.pos.grid[row][col] = player;
    this.pos.moves += 1;
    const line = winLine(this.pos.grid, player);
    if (line) this.pos.win = { player, line };
    this.pos.turn = player === HUMAN ? ENGINE : HUMAN;
    return true;
  }

  private emptyCells(): [number, number][] {
    const cells: [number, number][] = [];
    for (let row = 0; row < 3; row += 1) {
      for (let col = 0; col < 3; col += 1) {
        if (this.pos.grid[row][col] === 0) cells.push([row, col]);
      }
    }
    return cells;
  }

  private best(): [number, number] {
    // The solver counts X as the side that moved first; when the other side starts, its marks play X.
    const swap = (value: number) => (this.first === "other" && value !== 0 ? 3 - value : value);
    const scores = threeScores({ grid: this.pos.grid.map((row) => row.map(swap)), turn: swap(this.pos.turn) });
    let best: [number, number] | null = null;
    let bestScore = -Infinity;
    for (const [row, col] of this.emptyCells()) {
      const score = scores.get(row * 3 + col);
      if (score !== undefined && score > bestScore) {
        bestScore = score;
        best = [row, col];
      }
    }
    if (!best) throw new Error("no engine move in a finished position");
    return best;
  }

  async engineAsk(lang: Locale): Promise<Ask> {
    this.engineCell = this.best();
    const [row, col] = this.engineCell;
    return {
      instruction: pickBest("three", "point_cell_empty", lang, askFields(row, col)),
      targetId: `three_cell_${row + 1}_${col + 1}`,
    };
  }

  async applyEngine(): Promise<string> {
    if (!this.engineCell) this.engineCell = this.best();
    const [row, col] = this.engineCell;
    this.play(row, col, ENGINE);
    this.engineCell = null;
    return `three_cell_${row + 1}_${col + 1}`;
  }

  async botMove(level: Level, random: () => number = Math.random): Promise<string> {
    if (!botPlaysRandom(level, random)) return this.applyEngine();
    const [row, col] = randomOf(this.emptyCells(), random);
    this.play(row, col, ENGINE);
    this.engineCell = null;
    return `three_cell_${row + 1}_${col + 1}`;
  }

  async guideAsk(lang: Locale): Promise<Ask> {
    const [row, col] = this.best();
    return {
      instruction: pickBest("three", "point_cell_empty", lang, askFields(row, col)),
      targetId: `three_cell_${row + 1}_${col + 1}`,
    };
  }
}
