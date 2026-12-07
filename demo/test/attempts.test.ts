import { describe, expect, it } from "vitest";
import { addToScore, EMPTY_SCORE, hitOn, runTries, samplingFor } from "../src/model/attempts";
import { pickEngine, readChoice, wantsBrowser, IDLE_BROWSER, type BrowserState } from "../src/model/engine";

describe("retry after a miss", () => {
  it("asks greedy first, then samples at 0.7 with a new seed per try", () => {
    const values = [0.25, 0.5];
    const random = () => values.shift() ?? 0;
    expect(samplingFor(1, random)).toEqual({ temperature: 0, seed: null });
    const second = samplingFor(2, random);
    const third = samplingFor(3, random);
    expect(second.temperature).toBe(0.7);
    expect(third.temperature).toBe(0.7);
    expect(second.seed).not.toBe(third.seed);
  });

  it("stops at the first hit", async () => {
    const seen: number[] = [];
    const tries = await runTries(async (n) => {
      seen.push(n);
      return { hit: n === 2 };
    });
    expect(seen).toEqual([1, 2]);
    expect(hitOn(tries)).toBe(2);
  });

  it("stops after five misses", async () => {
    const tries = await runTries(async () => ({ hit: false }));
    expect(tries).toHaveLength(5);
    expect(hitOn(tries)).toBeNull();
  });

  it("counts hits per try and fully failed turns apart", () => {
    let score = addToScore(EMPTY_SCORE, 1);
    score = addToScore(score, 3);
    score = addToScore(score, null);
    expect(score).toEqual({ tries: [1, 0, 1, 0, 0], failed: 1 });
  });
});

describe("engine choice", () => {
  const ready: BrowserState = { ...IDLE_BROWSER, status: "ready", model: "deixis-0.8b" };
  const desktop = { webgpu: true, cautious: false };

  it("answers from the browser only when it holds the asked model", () => {
    expect(pickEngine("auto", "deixis-0.8b", ready)).toBe("browser");
    expect(pickEngine("auto", "deixis-0.8b-screen", ready)).toBe("server");
    expect(pickEngine("auto", "deixis-4b", ready)).toBe("server");
    expect(pickEngine("server", "deixis-0.8b", ready)).toBe("server");
    expect(pickEngine("browser", "deixis-0.8b", { ...ready, status: "loading" })).toBe("server");
  });

  it("loads the browser model on capable desktops, or when picked", () => {
    expect(wantsBrowser("auto", "deixis-0.8b", desktop)).toBe(true);
    expect(wantsBrowser("auto", "deixis-0.8b", { webgpu: true, cautious: true })).toBe(false);
    expect(wantsBrowser("browser", "deixis-0.8b", { webgpu: true, cautious: true })).toBe(true);
    expect(wantsBrowser("browser", "deixis-0.8b", { webgpu: false, cautious: false })).toBe(false);
    expect(wantsBrowser("auto", "deixis-4b", desktop)).toBe(false);
    expect(wantsBrowser("server", "deixis-0.8b", desktop)).toBe(false);
  });

  it("reads the stored choice", () => {
    expect(readChoice(null)).toBe("auto");
    expect(readChoice("server")).toBe("server");
    expect(readChoice("junk")).toBe("auto");
  });
});
