/// <reference lib="webworker" />
/**
 * The 0.8B in the browser: Transformers.js on WebGPU in a worker.
 *
 * Files: every model folder carries manifest.json (version and file sizes). The worker downloads each file
 * once with one GET, reports progress, and keeps it in Cache Storage, so a second visit loads from disk.
 * Transformers.js then reads every file through env.fetch, which answers from that cache.
 * Graphs: fp16 vision encoder and embedding with the q4f16 decoder (ONNX parity, plan/LOG.md 2026-12-06 08:10Z).
 */

import { AutoModelForImageTextToText, AutoProcessor, RawImage, env, random } from "@huggingface/transformers";
import type { Task } from "./parser";

export type WorkerRequest =
  | { type: "load"; folder: string }
  | {
      type: "ask";
      id: number;
      image: ImageData;
      prompt: string;
      task: Task;
      temperature: number;
      seed: number | null;
    };

export type WorkerReply =
  | { type: "progress"; folder: string; loaded: number; total: number; cached: boolean }
  | { type: "ready"; folder: string; loadMs: number; cached: boolean }
  | { type: "loadError"; folder: string; message: string }
  | { type: "answer"; id: number; raw: string; ms: number }
  | { type: "askError"; id: number; message: string };

interface Manifest {
  version: string;
  files: { path: string; size: number }[];
}

// Same caps and stop ids as the Space (demo/space/app.py MAX_NEW_TOKENS; eos and <|im_end|>).
const MAX_NEW_TOKENS: Record<Task, number> = { click: 24, box: 32, drag: 48 };
const STOP_IDS = [248044, 248046];
const DTYPES = { vision_encoder: "fp16", embed_tokens: "fp16", decoder_model_merged: "q4f16" } as const;
const CACHE_PREFIX = "deixis-model-";

const post = (reply: WorkerReply) => (self as unknown as DedicatedWorkerGlobalScope).postMessage(reply);

let cache: Cache | null = null;
const networkFetch = fetch.bind(self);

// Every file Transformers.js asks for comes from the cache filled below; anything else (an optional file
// it probes) goes to the network once.
env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = `${self.location.origin}/models/`;
env.useBrowserCache = false;
env.fetch = async (input: string | URL, init?: RequestInit) => {
  const url = String(input);
  const hit = cache ? await cache.match(url) : undefined;
  return hit ?? networkFetch(url, init);
};
// The ONNX Runtime files ship with the page (vite.config.ts); no CDN request.
if (env.backends.onnx.wasm) {
  env.backends.onnx.wasm.wasmPaths = {
    mjs: `${self.location.origin}/ort/ort-wasm-simd-threaded.asyncify.js`,
    wasm: `${self.location.origin}/ort/ort-wasm-simd-threaded.asyncify.wasm`,
  };
}

/** Download the files not cached yet, one GET each, and report bytes as they arrive. */
async function fill(folder: string, manifest: Manifest): Promise<boolean> {
  const name = `${CACHE_PREFIX}${folder}-${manifest.version}`;
  for (const key of await caches.keys()) {
    if (key.startsWith(`${CACHE_PREFIX}${folder}-`) && key !== name) await caches.delete(key);
  }
  cache = await caches.open(name);
  const total = manifest.files.reduce((sum, file) => sum + file.size, 0);
  let loaded = 0;
  let fromDisk = true;
  for (const file of manifest.files) {
    const url = `${env.localModelPath}${folder}/${file.path}`;
    if (await cache.match(url)) {
      loaded += file.size;
      continue;
    }
    fromDisk = false;
    const response = await networkFetch(url);
    if (!response.ok || !response.body) throw new Error(`${file.path}: ${response.status}`);
    const chunks: Uint8Array[] = [];
    const reader = response.body.getReader();
    let lastPost = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      if (performance.now() - lastPost > 200) {
        lastPost = performance.now();
        post({ type: "progress", folder, loaded, total, cached: false });
      }
    }
    await cache.put(url, new Response(new Blob(chunks as BlobPart[]), { headers: { "Content-Type": "application/octet-stream" } }));
  }
  post({ type: "progress", folder, loaded: total, total, cached: fromDisk });
  return fromDisk;
}

type Loaded = {
  folder: string;
  processor: Awaited<ReturnType<typeof AutoProcessor.from_pretrained>>;
  model: Awaited<ReturnType<typeof AutoModelForImageTextToText.from_pretrained>>;
};
let current: Promise<Loaded> | null = null;

async function load(folder: string): Promise<Loaded> {
  const started = performance.now();
  const previous = current ? await current.catch(() => null) : null;
  if (previous?.folder === folder) return previous;
  await previous?.model.dispose();
  const adapter = await (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu?.requestAdapter();
  if (!adapter) throw new Error("no WebGPU adapter");
  const manifestResponse = await networkFetch(`${env.localModelPath}${folder}/manifest.json`, { cache: "no-store" });
  if (!manifestResponse.ok) throw new Error(`no browser build (${manifestResponse.status})`);
  const cached = await fill(folder, (await manifestResponse.json()) as Manifest);
  const processor = await AutoProcessor.from_pretrained(folder);
  const model = await AutoModelForImageTextToText.from_pretrained(folder, { device: "webgpu", dtype: DTYPES });
  const loaded = { folder, processor, model };
  // The first generation compiles the WebGPU shaders; doing it here keeps that wait off the first real answer.
  const blank = new ImageData(new Uint8ClampedArray(320 * 200 * 4).fill(255), 320, 200);
  await answer(loaded, { type: "ask", id: 0, image: blank, prompt: "the first button", task: "click", temperature: 0, seed: null });
  post({ type: "ready", folder, loadMs: performance.now() - started, cached });
  return loaded;
}

async function answer(loaded: Loaded, request: Extract<WorkerRequest, { type: "ask" }>): Promise<string> {
  const { processor, model } = loaded;
  const messages = [{ role: "user", content: [{ type: "image" }, { type: "text", text: request.prompt }] }];
  // Extra options reach the chat template as variables (tokenization_utils.js apply_chat_template ...kwargs).
  const options = { tokenize: false, add_generation_prompt: true, enable_thinking: false } as { tokenize: false; add_generation_prompt: true };
  const text = processor.apply_chat_template(messages, options);
  const { data, width, height } = request.image;
  const image = new RawImage(new Uint8ClampedArray(data.buffer), width, height, 4).rgb();
  const inputs = await processor(image, text);
  const sample = request.temperature > 0;
  if (sample && request.seed !== null) random.seed(request.seed);
  const generated = await model.generate({
    ...inputs,
    max_new_tokens: MAX_NEW_TOKENS[request.task],
    do_sample: sample,
    ...(sample ? { temperature: request.temperature, top_k: 0, top_p: 1 } : {}),
    eos_token_id: STOP_IDS,
  });
  const sequences = (generated as { sequences?: unknown }).sequences ?? generated;
  const prompt = (inputs.input_ids as { dims: number[] }).dims.at(-1);
  const completion = (sequences as { slice(...args: unknown[]): Parameters<typeof processor.batch_decode>[0] }).slice(null, [prompt, null]);
  return processor.batch_decode(completion, { skip_special_tokens: true })[0];
}

// One request at a time on the GPU.
let queue: Promise<unknown> = Promise.resolve();

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const request = event.data;
  if (request.type === "load") {
    const loading = load(request.folder);
    current = loading;
    loading.catch((error) => post({ type: "loadError", folder: request.folder, message: String(error?.message ?? error) }));
    return;
  }
  queue = queue.then(async () => {
    const started = performance.now();
    try {
      if (!current) throw new Error("no model loaded");
      const raw = await answer(await current, request);
      post({ type: "answer", id: request.id, raw, ms: performance.now() - started });
    } catch (error) {
      post({ type: "askError", id: request.id, message: String((error as Error)?.message ?? error) });
    }
  });
};
