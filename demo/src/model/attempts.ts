/** Retry after a miss: try 1 is greedy, every later try samples at temperature 0.7 with a new seed (paper RQ4: sampled answers find hits greedy misses). */

export const MAX_TRIES = 5;
export const RETRY_TEMPERATURE = 0.7;

export interface Sampling {
  temperature: number;
  seed: number | null;
}

/** Sampling for try `n` (1-based). */
export function samplingFor(n: number, random: () => number = Math.random): Sampling {
  if (n <= 1) return { temperature: 0, seed: null };
  return { temperature: RETRY_TEMPERATURE, seed: Math.floor(random() * 2 ** 31) };
}

export interface Tried {
  hit: boolean;
}

/** Run tries until one hits or `max` ran; each try sees its number and sampling. An error ends the run and propagates. */
export async function runTries<R extends Tried>(
  tryOnce: (n: number, sampling: Sampling) => Promise<R>,
  { max = MAX_TRIES, random = Math.random, onTry }: { max?: number; random?: () => number; onTry?: (tries: R[]) => void } = {},
): Promise<R[]> {
  const tries: R[] = [];
  for (let n = 1; n <= max; n += 1) {
    const result = await tryOnce(n, samplingFor(n, random));
    tries.push(result);
    onTry?.([...tries]);
    if (result.hit) break;
  }
  return tries;
}

/** Hits on try 1 to 5, and turns where all five tries failed (the game paused there). */
export interface TryScore {
  tries: number[];
  failed: number;
}

export const EMPTY_SCORE: TryScore = { tries: Array(MAX_TRIES).fill(0), failed: 0 };

/** The 1-based try that hit, or null when every try missed. */
export function hitOn(tries: Tried[]): number | null {
  const index = tries.findIndex((tried) => tried.hit);
  return index === -1 ? null : index + 1;
}

export function addToScore(score: TryScore, hit: number | null): TryScore {
  if (hit === null) return { tries: score.tries, failed: score.failed + 1 };
  const tries = [...score.tries];
  tries[hit - 1] += 1;
  return { tries, failed: score.failed };
}
