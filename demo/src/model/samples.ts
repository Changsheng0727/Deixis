/** Live gallery samples: our own DeixisBench screens with known targets, so every chip is scored and retried. */

import samples from "../data/live-samples.json";
import { hitTest, type BoxPx, type ImageSize } from "./hit";
import type { Answer, Task } from "./parser";

export interface SampleChip {
  task: Task;
  instruction: string;
  /** click and box targets, in image pixels. */
  target?: BoxPx;
  dragStart?: BoxPx;
  dragEnd?: BoxPx;
  /** The target is not on the screen: the right answer is not_found. */
  absent?: boolean;
}

export interface Sample {
  id: string;
  app: string;
  lang: string;
  viewport: string;
  theme: string;
  image: string;
  size: ImageSize;
  chips: SampleChip[];
}

export const SAMPLES = samples as Sample[];

/** A box answer counts when it overlaps the target at IoU 0.5 or more. */
export const BOX_IOU = 0.5;

function iou(a: BoxPx, b: BoxPx): number {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = w * h;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

/** Click: the point is inside the target. Box: IoU at least 0.5. Drag: both ends inside their regions. Absent: not_found. */
export function scoreChip(chip: SampleChip, answer: Answer, size: ImageSize): boolean {
  if (chip.absent) return answer === "not_found";
  if (answer === null || answer === "not_found") return false;
  if (chip.task === "drag") {
    if (!("start" in answer)) return false;
    return hitTest(answer.start, chip.dragStart ?? null, size) && hitTest(answer.end, chip.dragEnd ?? null, size);
  }
  if (!Array.isArray(answer) || !chip.target) return false;
  if (chip.task === "click") return answer.length === 2 && hitTest(answer as [number, number], chip.target, size);
  if (answer.length !== 4) return false;
  const px = answer.map((edge, index) => (edge / 1000) * size[index % 2]) as BoxPx;
  return iou(px, chip.target) >= BOX_IOU;
}
