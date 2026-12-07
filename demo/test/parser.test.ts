import { readFileSync } from "node:fs";
import { describe, expect, test } from "vitest";
import { hitTest, toGrid } from "../src/model/hit";
import { parseAnswer, parseBoxAnswer, parseDragAnswer, parseTaskAnswer } from "../src/model/parser";

const answers: { cases: { file: string; task: "click" | "box" | "drag"; raw_answer: string; expected: unknown }[] } = JSON.parse(
  readFileSync(new URL("../fixtures/harness-answers.json", import.meta.url), "utf8"),
);

describe("parser against recorded harness outputs", () => {
  const count: Record<string, number> = {};
  for (const { file, task, raw_answer: raw, expected } of answers.cases) {
    count[task] = (count[task] ?? 0) + 1;
    test(`${file} line: ${raw}`, () => {
      expect(parseTaskAnswer(raw, task)).toEqual(expected);
    });
  }

  test("samples at least 20 recorded answers per task", () => {
    expect(count).toEqual({ click: 40, box: 20, drag: 20 });
  });
});

describe("parser rules of the harness", () => {
  test("json point", () => {
    expect(parseAnswer('{"x": 125, "y": 990}')).toEqual([125, 990]);
  });

  test("point inside a fenced response", () => {
    expect(parseAnswer('Result:\n```json\n{"x": 500, "y": 250}\n```')).toEqual([500, 250]);
  });

  test("rejects invalid coordinates", () => {
    expect(parseAnswer('{"x": -1, "y": 40}')).toBeNull();
    expect(parseAnswer('{"x": 1001, "y": 40}')).toBeNull();
    expect(parseAnswer('{"x": 1.5, "y": 40}')).toBeNull();
    expect(parseAnswer('{"x": true, "y": 40}')).toBeNull();
    expect(parseAnswer("no point")).toBeNull();
    expect(parseAnswer(null)).toBeNull();
  });

  test("not found marker", () => {
    expect(parseAnswer('{"not_found": true}')).toBe("not_found");
    expect(parseAnswer('Result:\n```json\n{"not_found": true}\n```')).toBe("not_found");
    expect(parseAnswer('{"not_found": false}')).toBeNull();
    expect(parseAnswer('{"not_found": "true"}')).toBeNull();
  });

  test("integral floats are not integers, like Python", () => {
    expect(parseAnswer('{"x": 1.0, "y": 40}')).toBeNull();
    expect(parseAnswer('{"x": 1e2, "y": 40}')).toBeNull();
    expect(parseAnswer('{"x": NaN, "y": 40, "not_found": true}')).toBe("not_found");
  });

  test("first valid object wins and braces inside strings are ignored", () => {
    expect(parseAnswer('{"x": 1001, "y": 40} {"x": 7, "y": 8}')).toEqual([7, 8]);
    expect(parseAnswer('{"x": 1001, "y": 40} {"not_found": true}')).toBe("not_found");
    expect(parseAnswer('{"x": 1001, "y": 40} {"not_found": false}')).toBeNull();
    expect(parseAnswer('{"note": "a } brace", "x": 3, "y": 4}')).toEqual([3, 4]);
    expect(parseAnswer("{'x': 1, 'y': 2}")).toBeNull();
    expect(parseAnswer('{"a": {"x": 1, "y": 2}}')).toEqual([1, 2]);
    expect(parseAnswer('{"x": 01, "y": 2}')).toBeNull();
  });

  test("box answers", () => {
    expect(parseBoxAnswer('{"box": [210, 779, 520, 805]}')).toEqual([210, 779, 520, 805]);
    expect(parseBoxAnswer('{"box": [0, 0, 1000, 1000]}')).toEqual([0, 0, 1000, 1000]);
    expect(parseBoxAnswer('{"box": [0, 0, 1001, 1000]}')).toBeNull();
    expect(parseBoxAnswer('{"box": [0, 0, 1000]}')).toBeNull();
    expect(parseBoxAnswer('{"box": [0, 0, 1000, 1000.0]}')).toBeNull();
    expect(parseBoxAnswer('{"box": "0 0 10 10"}')).toBeNull();
    expect(parseBoxAnswer('{"not_found": true}')).toBe("not_found");
  });

  test("drag answers", () => {
    expect(parseDragAnswer('{"start": {"x": 112, "y": 706}, "end": {"x": 112, "y": 706}}')).toEqual({
      start: [112, 706],
      end: [112, 706],
    });
    expect(parseDragAnswer('{"start": {"x": 112, "y": 706}, "end": {"x": 1001, "y": 706}}')).toBeNull();
    expect(parseDragAnswer('{"start": {"x": 112}, "end": {"x": 1, "y": 2}}')).toBeNull();
    expect(parseDragAnswer('{"start": {"x": 112, "y": 706}}')).toBeNull();
    expect(parseDragAnswer('{"not_found": true}')).toBe("not_found");
  });

  test("task rules share the refusal marker", () => {
    expect(parseTaskAnswer('{"box": [1, 2, 3, 4]}', "click")).toBeNull();
    expect(parseTaskAnswer('{"x": 1, "y": 2}', "box")).toBeNull();
    expect(parseTaskAnswer('{"x": 1, "y": 2}', "drag")).toBeNull();
  });
});

describe("hit rule of the harness", () => {
  const box: [number, number, number, number] = [100, 200, 300, 600];

  test("includes the box edges", () => {
    const size: [number, number] = [1000, 800];
    expect(hitTest([200, 400], box, size)).toBe(true);
    expect(hitTest([100, 250], box, size)).toBe(true);
    expect(hitTest([300, 750], box, size)).toBe(true);
    expect(hitTest([310, 500], box, size)).toBe(false);
    expect(hitTest(null, box, size)).toBe(false);
    expect(hitTest("not_found", box, size)).toBe(false);
    expect(hitTest([500, 500], null, size)).toBe(false);
  });

  test("pixel and grid conversions round trip", () => {
    const size: [number, number] = [780, 1688];
    expect(toGrid([390, 844], size)).toEqual([500, 500]);
    expect(toGrid([0, 0], size)).toEqual([0, 0]);
  });
});
