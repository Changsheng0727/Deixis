import { describe, expect, it } from "vitest";
import fixtures from "../fixtures/harness-prompts.json";
import { buildPrompt } from "../src/model/prompt";
import type { Task } from "../src/model/parser";

describe("browser prompt", () => {
  it("matches the harness refusal prompt for every task and target", () => {
    const prompts = fixtures.prompts as Record<string, string>;
    for (const task of ["click", "box", "drag"] as Task[]) {
      fixtures.targets.forEach((target, index) => {
        expect(buildPrompt(target, task)).toBe(prompts[`refusal:${task}:${index}`]);
      });
    }
  });
});
