import type { NotFound, Point } from "./parser";

export type BoxPx = [number, number, number, number];
export type ImageSize = [number, number];

export function hitTest(point: Point | NotFound | null, box: BoxPx | null, imageSize: ImageSize): boolean {
  if (point === null || point === "not_found" || box === null) return false;
  const x = point[0] / 1000;
  const y = point[1] / 1000;
  const width = imageSize[0];
  const height = imageSize[1];
  return box[0] / width <= x && x <= box[2] / width && box[1] / height <= y && y <= box[3] / height;
}

/** The page's verdict on a turn: the element under the answer point is the engine's target. */
export function hitVerdict(elementAt: string | null, targetId: string): boolean {
  return elementAt !== null && elementAt === targetId;
}

export function toPixels(point: Point, imageSize: ImageSize): Point {
  return [(point[0] / 1000) * imageSize[0], (point[1] / 1000) * imageSize[1]];
}

export function boxCentre(box: BoxPx): Point {
  return [Math.round((box[0] + box[2]) / 2), Math.round((box[1] + box[3]) / 2)];
}

export function toGrid(pointPx: Point, imageSize: ImageSize): Point {
  const clamp = (value: number) => Math.min(1000, Math.max(0, Math.round(value)));
  return [clamp((pointPx[0] / imageSize[0]) * 1000), clamp((pointPx[1] / imageSize[1]) * 1000)];
}
