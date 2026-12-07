/** The stage a game's bench page is laid out on, and the frame the model is sent: the bench's own render sizes. */

import type { GameId } from "../instructions";
import { toPixels, type BoxPx, type ImageSize } from "./hit";
import type { Point } from "./parser";

export interface Stage {
  /** Layout size of the bench page in CSS pixels. */
  width: number;
  height: number;
  /** Frame pixels per CSS pixel (the bench's device scale factor). */
  ratio: number;
}

/** The bench's desktop render: 1280 x 800 at 1x. */
export const DESKTOP_STAGE: Stage = { width: 1280, height: 800, ratio: 1 };
/** The bench's mobile render: 390 x 844 at 2x, a 780 x 1688 frame. */
export const MOBILE_STAGE: Stage = { width: 390, height: 844, ratio: 2 };

/**
 * Stickrows is sent as the mobile render: its sticks are 16 CSS pixels wide, and on the games click
 * eval (EN, TR and DE items) Deixis-0.8B hits a stick on 26 of 29 mobile renders against 11 of 24
 * desktop ones (Deixis-4B: 29 of 29 against 23 of 24).
 */
export function stageFor(game: GameId): Stage {
  return game === "sticks" ? MOBILE_STAGE : DESKTOP_STAGE;
}

/** Size of the captured frame in pixels. */
export function frameSize(stage: Stage): ImageSize {
  return [stage.width * stage.ratio, stage.height * stage.ratio];
}

/** A 0 to 1000 answer as a point on the stage in CSS pixels, where the bench page is clicked. */
export function stagePoint(answer: Point, stage: Stage): Point {
  return toPixels(answer, [stage.width, stage.height]);
}

/** A stage box (CSS pixels) in frame pixels, for drawing on the frame and for scoring against it. */
export function frameBox(box: BoxPx, stage: Stage): BoxPx {
  return box.map((edge) => edge * stage.ratio) as BoxPx;
}
