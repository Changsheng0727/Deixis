/** Strings of the bench game pages. The app loads them and hands them to the page, so a failed locale request can never leave a label empty. */

import defaults from "../data/bench-strings.en.json";
import type { GameId } from "../instructions";

export type BenchStrings = Record<string, string>;

const DEFAULTS = defaults as Record<GameId, BenchStrings>;

/** The English strings bundled with the app. */
export function defaultBenchStrings(game: GameId): BenchStrings {
  return { ...DEFAULTS[game] };
}

interface LoadOptions {
  fetchImpl?: typeof fetch;
  attempts?: number;
  /** Wait before a retry, in ms. */
  delayMs?: number;
  /** Cap for one request, in ms. */
  timeoutMs?: number;
}

/**
 * Load the strings of one game in one locale, retrying a failed request.
 * Every key of the bundled English strings is always present in the result;
 * when the locale file cannot be loaded at all the result is those defaults.
 */
export async function loadBenchStrings(
  game: GameId,
  lang: string,
  { fetchImpl = fetch, attempts = 3, delayMs = 300, timeoutMs = 4000 }: LoadOptions = {},
): Promise<BenchStrings> {
  const base = defaultBenchStrings(game);
  if (lang === "en") return base;
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    if (attempt > 0) await new Promise((resolve) => setTimeout(resolve, delayMs));
    try {
      const response = await fetchImpl(`/bench/locales/${lang}.json`, { signal: AbortSignal.timeout(timeoutMs) });
      if (!response.ok) continue;
      const strings = ((await response.json()) as Record<string, BenchStrings | undefined>)[game];
      if (!strings) return base;
      for (const [key, value] of Object.entries(strings)) {
        if (typeof value === "string" && value) base[key] = value;
      }
      return base;
    } catch {
      // Try again; the defaults stand when every attempt fails.
    }
  }
  return base;
}
