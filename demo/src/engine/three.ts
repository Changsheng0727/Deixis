import { createGame, makeMove, type GameState } from "headless-tictactoe";
import { getScoredMoves } from "headless-tictactoe/ai";

/** Threefold grid: three rows top first, values 0 empty, 1 X, 2 O; turn is the side to move. */
export type ThreePosition = { grid: number[][]; turn: number };

export function threeState({ grid, turn }: ThreePosition): GameState {
  const flat = grid.flat();
  const x = flat.flatMap((value, index) => (value === 1 ? [index] : []));
  const o = flat.flatMap((value, index) => (value === 2 ? [index] : []));
  if (x.length !== o.length + (turn === 2 ? 1 : 0)) {
    throw new Error("three position does not match the side to move");
  }
  let state = createGame({ startingPlayer: "X" });
  for (let index = 0; index < x.length; index += 1) {
    state = makeMove(state, x[index]).state;
    const oCell = o[index];
    if (oCell !== undefined) state = makeMove(state, oCell).state;
  }
  return state;
}

/** Minimax score of every empty cell for the side to move; the best score marks the optimal moves. */
export function threeScores(position: ThreePosition): Map<number, number> {
  return new Map(getScoredMoves(threeState(position)).map((move) => [move.index, move.score]));
}
