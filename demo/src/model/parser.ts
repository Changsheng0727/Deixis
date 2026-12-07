export type Point = [number, number];
export type Box = [number, number, number, number];
export type Drag = { start: Point; end: Point };
export type NotFound = "not_found";
export type Task = "click" | "box" | "drag";

export type ClickAnswer = Point | NotFound | null;
export type BoxAnswer = Box | NotFound | null;
export type DragAnswer = Drag | NotFound | null;
export type Answer = ClickAnswer | BoxAnswer | DragAnswer;

const GRID_MAX = 1000;
const NUMBER = /-?(?:0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?/y;
const NON_FINITE = /(?:NaN|Infinity)/y;

function stringEnd(text: string, quote: number): number | null {
  for (let index = quote + 1; index < text.length; index += 1) {
    const char = text[index];
    if (char === "\\") index += 1;
    else if (char === '"') return index;
  }
  return null;
}

function token(text: string, index: number): { text: string; end: number; integral: boolean } | null {
  NON_FINITE.lastIndex = index;
  const special = text[index] === "-" ? null : NON_FINITE.exec(text);
  if (special) return { text: special[0], end: special.index + special[0].length, integral: false };
  if (text[index] === "-" && text.startsWith("-Infinity", index)) {
    return { text: "-Infinity", end: index + 9, integral: false };
  }
  NUMBER.lastIndex = index;
  const match = NUMBER.exec(text);
  if (!match) return null;
  return { text: match[0], end: match.index + match[0].length, integral: match[1] === undefined && match[2] === undefined };
}

function rawDecode(text: string, start: number): unknown | undefined {
  let out = "";
  let depth = 0;
  let index = start;
  while (index < text.length) {
    const char = text[index] as string;
    if (char === '"') {
      const end = stringEnd(text, index);
      if (end === null) return undefined;
      out += text.slice(index, end + 1);
      index = end + 1;
    } else if (char === "{" || char === "[") {
      depth += 1;
      out += char;
      index += 1;
    } else if (char === "}" || char === "]") {
      depth -= 1;
      out += char;
      index += 1;
      if (depth === 0) {
        try {
          return JSON.parse(out);
        } catch {
          return undefined;
        }
      }
      if (depth < 0) return undefined;
    } else if (char === "-" || (char >= "0" && char <= "9") || char === "N" || char === "I") {
      const found = token(text, index);
      if (!found) return undefined;
      out += found.integral ? found.text : `"${found.text}"`;
      index = found.end;
    } else {
      out += char;
      index += 1;
    }
  }
  return undefined;
}

type RecordValue = Record<string, unknown>;

function isRecord(value: unknown): value is RecordValue {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isGridValue(value: unknown): value is number {
  return typeof value === "number" && Number.isInteger(value) && value >= 0 && value <= GRID_MAX;
}

function objects(answer: string): RecordValue[] {
  const found: RecordValue[] = [];
  for (let offset = answer.indexOf("{"); offset !== -1; offset = answer.indexOf("{", offset + 1)) {
    const value = rawDecode(answer, offset);
    if (isRecord(value)) found.push(value);
  }
  return found;
}

export function parseAnswer(answer: string | null | undefined): ClickAnswer {
  if (typeof answer !== "string") return null;
  for (const value of objects(answer)) {
    const x = value.x;
    const y = value.y;
    if (isGridValue(x) && isGridValue(y)) return [x + 0, y + 0];
    if (value.not_found === true) return "not_found";
  }
  return null;
}

export function parseBoxAnswer(answer: string | null | undefined): BoxAnswer {
  if (typeof answer !== "string") return null;
  for (const value of objects(answer)) {
    const box = value.box;
    if (Array.isArray(box) && box.length === 4 && box.every(isGridValue)) {
      return box.map((edge) => edge + 0) as Box;
    }
    if (value.not_found === true) return "not_found";
  }
  return null;
}

export function parseDragAnswer(answer: string | null | undefined): DragAnswer {
  if (typeof answer !== "string") return null;
  for (const value of objects(answer)) {
    const start = value.start;
    const end = value.end;
    if (
      isRecord(start) &&
      isRecord(end) &&
      isGridValue(start.x) &&
      isGridValue(start.y) &&
      isGridValue(end.x) &&
      isGridValue(end.y)
    ) {
      return { start: [start.x + 0, start.y + 0], end: [end.x + 0, end.y + 0] };
    }
    if (value.not_found === true) return "not_found";
  }
  return null;
}

export function parseTaskAnswer(answer: string | null | undefined, task: Task): Answer {
  if (task === "box") return parseBoxAnswer(answer);
  if (task === "drag") return parseDragAnswer(answer);
  return parseAnswer(answer);
}
