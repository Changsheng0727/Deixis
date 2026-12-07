import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { copyFileSync, mkdirSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { defineConfig, type Plugin } from "vitest/config";

/** The browser engine loads ONNX Runtime's wasm from /ort/ on our own origin (its default is a CDN). */
function ortFiles(): Plugin {
  const fromTransformers = createRequire(createRequire(import.meta.url).resolve("@huggingface/transformers"));
  const dist = dirname(fromTransformers.resolve("onnxruntime-web"));
  // The module goes out as .js: the test container's nginx serves .mjs as octet-stream, which a module import refuses.
  const files = [
    ["ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.js"],
    ["ort-wasm-simd-threaded.asyncify.wasm", "ort-wasm-simd-threaded.asyncify.wasm"],
  ];
  return {
    name: "ort-files",
    apply: "build",
    closeBundle() {
      mkdirSync("dist/ort", { recursive: true });
      for (const [from, to] of files) copyFileSync(join(dist, from), join("dist/ort", to));
    },
  };
}

export default defineConfig({
  plugins: [react(), tailwindcss(), ortFiles()],
  build: { target: "esnext" },
  worker: { format: "es" },
  test: { include: ["test/**/*.test.ts"], reporters: ["verbose"] },
});
