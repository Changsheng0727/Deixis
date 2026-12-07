# Build export research

Research date: 2026-12-05. All code citations use immutable commits or model
revisions.

## llama.cpp GGUF and mmproj support

Supported at llama.cpp commit
[`8b8de44c`](https://github.com/ggml-org/llama.cpp/tree/8b8de44c287ae2390adbb7a6d7e251f514602c43).

- The converter's text architecture map contains
  `"Qwen3_5ForConditionalGeneration": "qwen"` in
  [`conversion/__init__.py` lines 303-309](https://github.com/ggml-org/llama.cpp/blob/8b8de44c287ae2390adbb7a6d7e251f514602c43/conversion/__init__.py#L303-L309).
- The mmproj map contains
  `"Qwen3_5ForConditionalGeneration": "qwen3vl"` in
  [`conversion/__init__.py` lines 455-460](https://github.com/ggml-org/llama.cpp/blob/8b8de44c287ae2390adbb7a6d7e251f514602c43/conversion/__init__.py#L455-L460).
- The text implementation explicitly registers
  `Qwen3_5ForConditionalGeneration` and writes the Qwen3.5 MRoPE sections in
  [`conversion/qwen.py` lines 740-759](https://github.com/ggml-org/llama.cpp/blob/8b8de44c287ae2390adbb7a6d7e251f514602c43/conversion/qwen.py#L740-L759).
- The vision implementation explicitly registers the same architecture as an
  `MmprojModel`, sets the Qwen3-VL projector type, and filters out text tensors
  in
  [`conversion/qwen3vl.py` lines 24-26](https://github.com/ggml-org/llama.cpp/blob/8b8de44c287ae2390adbb7a6d7e251f514602c43/conversion/qwen3vl.py#L24-L26) and
  [`conversion/qwen3vl.py` lines 51-88](https://github.com/ggml-org/llama.cpp/blob/8b8de44c287ae2390adbb7a6d7e251f514602c43/conversion/qwen3vl.py#L51-L88).

Conclusion: the pinned converter has explicit text and mmproj support for the
checkpoint architecture. `gguf.sh` downloads the requested immutable revision
first because `convert_hf_to_gguf.py` accepts a local checkpoint path and has no
Hub revision argument.

## MLX-VLM support

Supported at MLX-VLM tag
[`v0.8.3`](https://github.com/Neywa-Labs/mlx-vlm/tree/d3effe6db7dbb16747529738b985709da36b864f).

- Its Qwen3.5 model constructs both `VisionModel` and `LanguageModel` in
  [`qwen3_5.py` lines 49-56](https://github.com/Neywa-Labs/mlx-vlm/blob/d3effe6db7dbb16747529738b985709da36b864f/mlx_vlm/models/qwen3_5/qwen3_5.py#L49-L56).
- The same implementation exposes the language model's `quant_predicate` in
  [`qwen3_5.py` lines 177-179](https://github.com/Neywa-Labs/mlx-vlm/blob/d3effe6db7dbb16747529738b985709da36b864f/mlx_vlm/models/qwen3_5/qwen3_5.py#L177-L179).
- The converter passes `revision` into model resolution and accepts group size
  and bit width in
  [`convert.py` lines 297-320](https://github.com/Neywa-Labs/mlx-vlm/blob/d3effe6db7dbb16747529738b985709da36b864f/mlx_vlm/convert.py#L297-L320) and
  [`convert.py` lines 500-539](https://github.com/Neywa-Labs/mlx-vlm/blob/d3effe6db7dbb16747529738b985709da36b864f/mlx_vlm/convert.py#L500-L539).

Conclusion: the pinned release has direct Qwen3.5 VLM conversion and
quantization support. The conversion code excludes multimodal modules from its
base quantization predicate, so the 4-bit and 8-bit labels describe the
language-model quantization.

## onnx-community state

An official onnx-community Qwen3.5 build exists:
[`onnx-community/Qwen3.5-0.8B-ONNX`](https://huggingface.co/onnx-community/Qwen3.5-0.8B-ONNX/tree/8fe9dbe3fb39fe902e18df9be84b6a0ac77ae0f6).
Its immutable revision contains the flat Transformers.js layout with
`decoder_model_merged_q4f16.onnx`, `embed_tokens_q4f16.onnx`, and
`vision_encoder_q4f16.onnx` under `onnx/`.

The exact onnx-community export tool is not public. The current request for the
Qwen3.5 export script remains open in
[`transformers.js` issue 1574](https://github.com/huggingface/transformers.js/issues/1574),
and the matching model discussion asks for the same missing script in
[`Qwen3.5-0.8B-ONNX` discussion 6](https://huggingface.co/onnx-community/Qwen3.5-0.8B-ONNX/discussions/6).
At pinned Optimum ONNX commit
[`46533fb6`](https://github.com/huggingface/optimum-onnx/tree/46533fb66570021f52a39d77112b703762fdaada),
a source search for `qwen3_5` returns no exporter registration. The available
evidence therefore does not support claiming that the published model was
produced by Optimum.

An onnx-community Holo build also exists at
[`onnx-community/Holo-3.1-0.8B`](https://huggingface.co/onnx-community/Holo-3.1-0.8B/tree/2226dfd1afcbe1f06aca0151275deb9ebaf04f3a).
It declares `onnxruntime_genai`, stores separate `cpu/` and `gpu/` packages,
and uses `model.onnx`, `embedding.onnx`, and `vision.onnx`. Its
[`cpu/model_config.json`](https://huggingface.co/onnx-community/Holo-3.1-0.8B/blob/2226dfd1afcbe1f06aca0151275deb9ebaf04f3a/cpu/model_config.json)
contains a build path under `olive-recipes/Qwen-Qwen3.5-0.8B`. This is evidence
of an Olive recipe, but that artifact layout is ONNX Runtime GenAI rather than
the required Transformers.js layout.

## ONNX implementation choice

The script uses Mobius commit
[`6bbbcbdd`](https://github.com/onnxruntime/mobius/tree/6bbbcbdd85ffbc4b2525e273521246bcefc99901)
as the available source-pinned bridge:

- Its registry maps `qwen3_5` to `Qwen35VL3ModelCausalLMModel` with task
  `hybrid-qwen-vl` in
  [`_registry.py` lines 880-894](https://github.com/onnxruntime/mobius/blob/6bbbcbdd85ffbc4b2525e273521246bcefc99901/src/mobius/_registry.py#L880-L894).
- That task explicitly builds decoder, vision encoder, and embedding graphs,
  with hybrid KV and DeltaNet cache handling, in
  [`_vision_language_3model.py` lines 427-455](https://github.com/onnxruntime/mobius/blob/6bbbcbdd85ffbc4b2525e273521246bcefc99901/src/mobius/tasks/_vision_language_3model.py#L427-L455).
- Transformers.js registers `qwen3_5` for
  `Qwen3_5ForConditionalGeneration` in
  [`registry.js` lines 398-403](https://github.com/huggingface/transformers.js/blob/367b140f273584c35c2c70aecc2c44c38aa33b9c/packages/transformers/src/models/registry.js#L398-L403)
  and its image-to-text session layout names the three graphs
  `embed_tokens`, `decoder_model_merged`, and `vision_encoder` in
  [`session_config.js` lines 57-66](https://github.com/huggingface/transformers.js/blob/367b140f273584c35c2c70aecc2c44c38aa33b9c/packages/transformers/src/models/session_config.js#L57-L66).
  Both entries exist in the npm release `4.3.2` (checked at git tag `4.3.2`
  on 2026-12-06), so the WebGPU test page pins `@huggingface/transformers@4.3.2`.
- ONNX Runtime documents weight-only INT4 conversion of MatMul to
  `MatMulNBits` and Gather to `GatherBlockQuantized` in its
  [quantization documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html#quantize-to-int4uint4).

`onnx.py` maps Mobius's three components into the published q4f16 filenames
and applies ONNX Runtime 1.32.0 symmetric INT4 weight quantization. It also
writes the raw f16 graphs as fp16 companions (`onnx/<name>_fp16.onnx`), which
`parity_onnx.py --variant` can select per component. This recipe
has source support for the architecture and the expected component split. It
has not been verified by exporting weights or loading the result in
Transformers.js WebGPU on this host. That end-to-end check is required before
publish.
