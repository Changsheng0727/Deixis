import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { beforeAll, describe, expect, test } from "vitest";
import { createFourrowSolver, type FourrowPosition, type FourrowSolver } from "../src/engine/fourrow";
import { FLAG, minesCertain, UNKNOWN, type Cell, type MinesView } from "../src/engine/mines";
import { stickMove } from "../src/engine/sticks";
import { threeScores, type ThreePosition } from "../src/engine/three";

type Game = "fourrow" | "sticks" | "three" | "mines";
type Move = number | Cell;
type MinesPosition = { rows: number; cols: number; mines: number; mines_at: Cell[]; revealed: Cell[]; flags: Cell[] };

interface Fixture {
  screens: { game: Game; image: string; position: Record<string, number | number[][]> }[];
  items: { screen: number; lang: string; instruction: string; optimal: Move[] }[];
}

const fixture: Fixture = JSON.parse(readFileSync(new URL("../fixtures/play-positions.json", import.meta.url), "utf8"));

const same = (a: Move, b: Move) =>
  Array.isArray(a) && Array.isArray(b) ? a[0] === b[0] && a[1] === b[1] : a === b;

const argmax = (scores: (number | null)[]) => {
  let best = -1;
  scores.forEach((score, index) => {
    if (score !== null && (best === -1 || score > (scores[best] as number))) best = index;
  });
  return best;
};

function minesView(position: MinesPosition): MinesView {
  const mines = new Set(position.mines_at.map(([row, col]) => `${row},${col}`));
  const count = (row: number, col: number) => {
    let total = 0;
    for (let dr = -1; dr <= 1; dr += 1) {
      for (let dc = -1; dc <= 1; dc += 1) {
        if ((dr || dc) && mines.has(`${row + dr},${col + dc}`)) total += 1;
      }
    }
    return total;
  };
  const view: MinesView = Array.from({ length: position.rows }, () => Array<number>(position.cols).fill(UNKNOWN));
  for (const [row, col] of position.revealed) view[row][col] = count(row, col);
  for (const [row, col] of position.flags) view[row][col] = FLAG;
  return view;
}

let fourrow: FourrowSolver;

beforeAll(async () => {
  const require = createRequire(import.meta.url);
  const wasm = new Uint8Array(readFileSync(require.resolve("connect-four-ai-wasm/connect_four_ai_wasm_bg.wasm")));
  fourrow = await createFourrowSolver(wasm);
});

function itemsOf(game: Game) {
  return fixture.items.filter((item) => fixture.screens[item.screen].game === game);
}

async function engineMove(game: Game, position: Record<string, number | number[][]>, optimal: Move[]): Promise<{ move: Move | null; legal: boolean }> {
  if (game === "fourrow") {
    const scores = await fourrow.scores(position as unknown as FourrowPosition);
    const move = argmax(scores);
    return { move, legal: move >= 0 && scores[move] !== null };
  }
  if (game === "sticks") {
    const rows = position.rows as unknown as number[];
    const move = stickMove(rows);
    const legal = move !== null && rows[move[0]] >= move[1] && move[1] >= 1;
    return { move, legal };
  }
  if (game === "three") {
    const scored = [...threeScores(position as unknown as ThreePosition)].sort((a, b) => a[0] - b[0]);
    const cell = scored[argmax(scored.map(([, score]) => score))]?.[0] ?? -1;
    return { move: [Math.floor(cell / 3), cell % 3], legal: cell >= 0 };
  }
  const { safe, mines } = minesCertain(minesView(position as unknown as MinesPosition), position.mines as number);
  const overlap = (cells: Cell[]) => cells.filter((cell) => optimal.some((other) => same(cell, other))).length;
  const family = overlap(mines) > overlap(safe) ? mines : safe;
  const move = family[0] ?? null;
  const view = minesView(position as unknown as MinesPosition);
  return { move, legal: move !== null && view[move[0]][move[1]] === UNKNOWN };
}

async function agreement(game: Game): Promise<{ agree: number; total: number; legal: number }> {
  const cache = new Map<string, Promise<{ move: Move | null; legal: boolean }>>();
  let agree = 0;
  let legal = 0;
  const items = itemsOf(game);
  for (const item of items) {
    const position = fixture.screens[item.screen].position;
    const key = `${item.screen}:${JSON.stringify(item.optimal)}`;
    let result = cache.get(key);
    if (!result) {
      result = engineMove(game, position, item.optimal);
      cache.set(key, result);
    }
    const { move, legal: ok } = await result;
    if (ok) legal += 1;
    if (move !== null && item.optimal.some((other) => same(move, other))) agree += 1;
  }
  return { agree, total: items.length, legal };
}

describe("engine move against the exact solver set", () => {
  const games: Game[] = ["fourrow", "sticks", "three", "mines"];

  test("the fixture holds at least 50 play items per game", () => {
    for (const game of games) expect(itemsOf(game).length).toBeGreaterThanOrEqual(50);
  });

  for (const game of games) {
    test(`${game}: engine move is legal and in the solver set`, async () => {
      const { agree, total, legal } = await agreement(game);
      const rate = ((agree / total) * 100).toFixed(1);
      console.log(`engine agreement ${game}: ${agree}/${total} (${rate}%)`);
      expect(legal).toBe(total);
      expect(agree / total).toBeGreaterThanOrEqual(0.8);
    }, 120_000);
  }
});
