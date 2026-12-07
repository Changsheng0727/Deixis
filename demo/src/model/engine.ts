/** Which engine answers: the 0.8B in the browser on WebGPU when it is loaded, the Space otherwise. */

import type { SpaceModelId } from "./space";

export type EngineChoice = "auto" | "browser" | "server";
export type EngineName = "browser" | "server";

export type BrowserStatus = "unavailable" | "idle" | "loading" | "ready" | "failed";

export interface BrowserState {
  status: BrowserStatus;
  /** The model the worker holds or is loading (a Space model id). */
  model: SpaceModelId | null;
  loaded: number;
  total: number;
  /** True when the files came from Cache Storage (second visit). */
  cached?: boolean;
  loadMs?: number;
  error?: string;
}

export const IDLE_BROWSER: BrowserState = { status: "idle", model: null, loaded: 0, total: 0 };

/** Folder under /models/ of each model the browser can run: only the 0.8B models have a browser build. */
export const BROWSER_MODELS: Partial<Record<SpaceModelId, string>> = {
  "deixis-0.8b": "deixis-0.8b-games",
  "deixis-0.8b-screen": "deixis-0.8b",
};

export interface Device {
  /** navigator.gpu returned an adapter. */
  webgpu: boolean;
  /** Phones and Safari get the browser model only when the visitor picks it: a 1.1 GB download, and Safari closed the tab over memory once. */
  cautious: boolean;
}

/** Whether the page should load the browser build of `model`. */
export function wantsBrowser(choice: EngineChoice, model: SpaceModelId, device: Device): boolean {
  if (!BROWSER_MODELS[model] || !device.webgpu || choice === "server") return false;
  return choice === "browser" || !device.cautious;
}

/** The engine for one ask: the browser only when it holds this model and is ready. */
export function pickEngine(choice: EngineChoice, model: SpaceModelId, browser: BrowserState): EngineName {
  if (choice === "server" || !BROWSER_MODELS[model]) return "server";
  return browser.status === "ready" && browser.model === model ? "browser" : "server";
}

export function readChoice(stored: string | null): EngineChoice {
  return stored === "browser" || stored === "server" ? stored : "auto";
}
