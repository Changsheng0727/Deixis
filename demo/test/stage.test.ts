import { describe, expect, it } from "vitest";
import { DESKTOP_STAGE, MOBILE_STAGE, frameBox, frameSize, stageFor, stagePoint } from "../src/model/stage";

describe("stage", () => {
  it("sends Stickrows as the bench's mobile render and the other games as the desktop one", () => {
    expect(stageFor("sticks")).toEqual({ width: 390, height: 844, ratio: 2 });
    for (const game of ["fourrow", "three", "mines"] as const) expect(stageFor(game)).toBe(DESKTOP_STAGE);
  });

  it("gives the frame sizes of the bench renders", () => {
    expect(frameSize(MOBILE_STAGE)).toEqual([780, 1688]);
    expect(frameSize(DESKTOP_STAGE)).toEqual([1280, 800]);
  });

  it("maps a 0 to 1000 answer to the stage point that is clicked", () => {
    expect(stagePoint([500, 500], MOBILE_STAGE)).toEqual([195, 422]);
    expect(stagePoint([1000, 1000], MOBILE_STAGE)).toEqual([390, 844]);
    expect(stagePoint([0, 0], MOBILE_STAGE)).toEqual([0, 0]);
    expect(stagePoint([250, 500], DESKTOP_STAGE)).toEqual([320, 400]);
  });

  it("scales a stage box to frame pixels", () => {
    expect(frameBox([100, 200, 116, 304], MOBILE_STAGE)).toEqual([200, 400, 232, 608]);
    expect(frameBox([564, 172, 580, 276], DESKTOP_STAGE)).toEqual([564, 172, 580, 276]);
  });

  it("puts an answer inside a box on the frame exactly when its stage point is inside the stage box", () => {
    // A 16 px stick on the mobile stage and answers one grid step either side of its edges.
    const box: [number, number, number, number] = [187, 300, 203, 404];
    const framed = frameBox(box, MOBILE_STAGE);
    const [frameWidth, frameHeight] = frameSize(MOBILE_STAGE);
    for (let x = 470; x <= 530; x += 1) {
      const answer: [number, number] = [x, 420];
      const [sx, sy] = stagePoint(answer, MOBILE_STAGE);
      const onStage = sx >= box[0] && sx <= box[2] && sy >= box[1] && sy <= box[3];
      const [fx, fy] = [(x / 1000) * frameWidth, (420 / 1000) * frameHeight];
      const onFrame = fx >= framed[0] && fx <= framed[2] && fy >= framed[1] && fy <= framed[3];
      expect(onFrame).toBe(onStage);
    }
  });
});
