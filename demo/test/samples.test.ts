import { describe, expect, test } from "vitest";
import { existsSync } from "node:fs";
import { SAMPLES, scoreChip, type SampleChip } from "../src/model/samples";

const SIZE: [number, number] = [1000, 1000];

describe("live samples", () => {
  test("cover the six apps, seven languages, both themes and both form factors, each with an absent chip", () => {
    expect(new Set(SAMPLES.map((s) => s.app))).toEqual(new Set(["editor", "sheet", "email", "shop", "settings", "calendar"]));
    expect(new Set(SAMPLES.map((s) => s.lang))).toEqual(new Set(["en", "tr", "de", "ja", "ko", "zh", "ru"]));
    expect(new Set(SAMPLES.map((s) => s.theme))).toEqual(new Set(["light", "dark"]));
    expect(SAMPLES.some((s) => s.viewport === "mobile")).toBe(true);
    for (const sample of SAMPLES) {
      expect(existsSync(`public${sample.image}`)).toBe(true);
      expect(sample.chips.some((chip) => chip.absent)).toBe(true);
      expect(sample.chips.length).toBeGreaterThanOrEqual(2);
      expect(sample.chips.length).toBeLessThanOrEqual(4);
    }
  });

  test("scoring follows the task", () => {
    const click: SampleChip = { task: "click", instruction: "", target: [100, 100, 200, 200] };
    expect(scoreChip(click, [150, 150], SIZE)).toBe(true);
    expect(scoreChip(click, [250, 150], SIZE)).toBe(false);
    expect(scoreChip(click, "not_found", SIZE)).toBe(false);
    const box: SampleChip = { task: "box", instruction: "", target: [100, 100, 200, 200] };
    expect(scoreChip(box, [100, 100, 190, 200], SIZE)).toBe(true);
    expect(scoreChip(box, [100, 100, 130, 130], SIZE)).toBe(false);
    const drag: SampleChip = { task: "drag", instruction: "", dragStart: [0, 0, 100, 100], dragEnd: [500, 500, 600, 600] };
    expect(scoreChip(drag, { start: [50, 50], end: [550, 550] }, SIZE)).toBe(true);
    expect(scoreChip(drag, { start: [50, 50], end: [450, 550] }, SIZE)).toBe(false);
    const absent: SampleChip = { task: "click", instruction: "", absent: true };
    expect(scoreChip(absent, "not_found", SIZE)).toBe(true);
    expect(scoreChip(absent, [10, 10], SIZE)).toBe(false);
  });
});
