export const UNKNOWN = -1;
export const FLAG = -2;

export interface Cell {
  x: number;
  y: number;
}

export interface SolveOptions {
  totalMines?: number;
  maxComponentCells?: number;
}

export interface SolveResult {
  probabilities: (number | null)[][];
  safe: Cell[];
  mines: Cell[];
  bestGuess: (Cell & { p: number }) | null;
  stats: {
    components: number;
    approximated: number;
    frontierCells: number;
    outsideCells: number;
    remainingMines: number;
    globalConstraintApplied: boolean;
    budgetRelaxed: boolean;
    contradiction: string | null;
  };
}

export function solve(board: number[][], options?: SolveOptions): SolveResult;
