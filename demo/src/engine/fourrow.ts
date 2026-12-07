import init, { Position, Solver } from "connect-four-ai-wasm";
import type { InitInput } from "connect-four-ai-wasm";

/** Fourrow grid: six rows bottom first, seven cells each, values 0, 1, 2. */
export type FourrowPosition = { grid: number[][]; turn: number };

export interface FourrowSolver {
  /** Exact score of every column from the side to move; null when the column is full. */
  scores(position: FourrowPosition): Promise<(number | null)[]>;
}

export type FourrowRequest = { id: number; position: FourrowPosition };
export type FourrowReply = { id: number; scores: (number | null)[]; error?: string };

export async function createFourrowSolver(wasm: InitInput): Promise<FourrowSolver> {
  await init({ module_or_path: wasm });
  const solver = new Solver();
  return {
    async scores({ grid, turn }) {
      const board: string[] = [];
      for (let row = 5; row >= 0; row -= 1) {
        board.push(grid[row].map((value) => (value === 0 ? "." : value === turn ? "x" : "o")).join(""));
      }
      return solver.getAllMoveScores(Position.fromBoardString(board.join(""))) as (number | null)[];
    },
  };
}
