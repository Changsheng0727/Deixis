import { findOptimalMove, isWinningState } from "../vendor/nimgame-ai/src/utils/nimTheory";

/** Stickrows move: row index 0-3 and the number of sticks taken. */
export type StickMove = [row: number, take: number];

export function stickMove(rows: number[]): StickMove | null {
  const move = findOptimalMove(rows, "normal");
  return move ? [move.heapIndex, move.takeCount] : null;
}

/** True when a position leaves the opponent without a winning line (normal play). */
export function stickMoveIsOptimal(rows: number[], [row, take]: StickMove): boolean {
  const after = [...rows];
  after[row] -= take;
  return !isWinningState(after, "normal");
}
