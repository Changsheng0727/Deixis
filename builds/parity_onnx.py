"""Answer the parity items with the exported ONNX graphs on onnxruntime (CPU).

Each component (embed_tokens, vision_encoder, decoder_model_merged) can run a
different graph variant: q4f16 by default, fp16 or fp32 via repeated
--variant COMPONENT=VARIANT flags, resolved to Transformers.js layout files
onnx/<name>_<variant>.onnx. The graphs are driven the way Mobius's own
integration test does: the embedding graph scatters the vision features onto
the image pad tokens, and the hybrid decoder runs one token per call because
the exported DeltaNet step only supports seq_len=1. Scoring is the harness
rule, so the output JSONL compares against the bf16 rows with
builds/parity.py.

Screenshots are capped at --max-pixels (default 2073600, 1920x1080) the way
the harness caps its transformers engine: the CPU vision graph materializes
quadratic attention scores, and an uncapped 4K Screenspot Pro frame
(32400 patches) needs tens of GB for the score tensor alone. The bf16
reference ran vLLM on GPU with fused attention and no cap, so this cap is a
documented parity difference, not a mirror of the reference.

onnxruntime, torch, and transformers are imported inside functions so the
pure wiring (feeds, cache carry, greedy loop) stays testable without them.
"""

from __future__ import annotations

import argparse
import json
import resource
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from parity_harness import (
    load_harness,
    report,
    score_record,
    select_examples,
    write_jsonl,
)

GRAPH_NAMES = {
    "decoder": "decoder_model_merged",
    "embedding": "embed_tokens",
    "vision_encoder": "vision_encoder",
}
VARIANTS = ("q4f16", "fp16", "fp32")
DEFAULT_VARIANT = "q4f16"

ORT_NUMPY_TYPES = {
    "tensor(float16)": np.float16,
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
}


def graph_filename(component: str, variant: str) -> str:
    if component not in GRAPH_NAMES:
        raise ValueError(
            f"Unknown component {component!r}; choose from {sorted(GRAPH_NAMES)}"
        )
    if variant not in VARIANTS:
        raise ValueError(
            f"Unknown variant {variant!r} for {component}; choose from {list(VARIANTS)}"
        )
    return f"{GRAPH_NAMES[component]}_{variant}.onnx"


def parse_variants(pairs: list[str]) -> dict[str, str]:
    """Expand repeated --variant COMPONENT=VARIANT flags over the defaults."""
    variants = dict.fromkeys(GRAPH_NAMES, DEFAULT_VARIANT)
    for pair in pairs:
        component, sep, variant = pair.partition("=")
        if not sep:
            raise ValueError(f"--variant expects COMPONENT=VARIANT, got {pair!r}")
        if component not in GRAPH_NAMES:
            raise ValueError(
                f"Unknown component {component!r}; choose from {sorted(GRAPH_NAMES)}"
            )
        variants[component] = variant
    for component, variant in variants.items():
        graph_filename(component, variant)  # validates the variant names
    return variants



def run_named(session, feeds):
    """onnxruntime returns outputs as a list; key them by output name."""
    names = [output.name for output in session.get_outputs()]
    return dict(zip(names, session.run(None, feeds)))

def ort_dtype(ort_type: str) -> Any:
    if ort_type not in ORT_NUMPY_TYPES:
        raise ValueError(f"Unsupported ONNX input type: {ort_type}")
    return ORT_NUMPY_TYPES[ort_type]


def input_types(session: Any) -> dict[str, str]:
    return {meta.name: meta.type for meta in session.get_inputs()}


def cap_processor_pixels(processor: Any, max_pixels: int | None) -> None:
    """Map max_pixels onto size.longest_edge, mirroring the harness rule."""
    if max_pixels is None:
        return
    image_processor = getattr(processor, "image_processor", None)
    size = getattr(image_processor, "size", None)
    try:
        limits = dict(size)
    except (TypeError, ValueError):
        raise RuntimeError(
            "This processor does not expose Qwen-style image size limits."
        ) from None
    minimum_pixels = limits.get("shortest_edge", 0)
    if max_pixels < minimum_pixels:
        raise ValueError(f"--max-pixels must be at least {minimum_pixels}.")
    limits["longest_edge"] = max_pixels
    image_processor.size = limits


def peak_rss_mb() -> float:
    """Peak RSS of this process in MiB (ru_maxrss is KiB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def cast_feeds(types_by_name: dict[str, str], feeds: dict[str, Any]) -> dict[str, np.ndarray]:
    """Cast every declared graph input to its ONNX dtype; fail on a gap."""
    missing = [name for name in types_by_name if name not in feeds]
    if missing:
        raise ValueError(f"Missing feeds for graph inputs: {missing}")
    return {
        name: np.asarray(feeds[name], dtype=ort_dtype(ort_type))
        for name, ort_type in types_by_name.items()
    }


def initial_cache_feeds(config: dict[str, Any], types_by_name: dict[str, str]) -> dict[str, np.ndarray]:
    """Zero caches for the hybrid decoder, shaped from the model config."""
    text = config["text_config"]
    conv_dim = (
        text["linear_key_head_dim"] * text["linear_num_key_heads"] * 2
        + text["linear_value_head_dim"] * text["linear_num_value_heads"]
    )
    feeds: dict[str, np.ndarray] = {}
    for name, ort_type in types_by_name.items():
        if not name.startswith("past_key_values."):
            continue
        if name.endswith((".key", ".value")):
            shape = (1, text["num_key_value_heads"], 0, text["head_dim"])
        elif name.endswith(".conv_state"):
            shape = (1, conv_dim, text["linear_conv_kernel_dim"] - 1)
        elif name.endswith(".recurrent_state"):
            shape = (
                1,
                text["linear_num_value_heads"],
                text["linear_key_head_dim"],
                text["linear_value_head_dim"],
            )
        else:
            raise ValueError(f"Unknown cache input: {name}")
        feeds[name] = np.zeros(shape, dtype=ort_dtype(ort_type))
    return feeds


def update_cache(
    feeds: dict[str, np.ndarray],
    outputs: dict[str, np.ndarray],
    types_by_name: dict[str, str],
) -> None:
    """Carry present.* decoder outputs into the next step's past_key_values.*."""
    for name, value in outputs.items():
        if not name.startswith("present."):
            continue
        past_name = "past_key_values." + name[len("present."):]
        if past_name in types_by_name:
            feeds[past_name] = value


def greedy_generate(
    decode_step: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
    embed_token: Callable[[int], np.ndarray],
    prompt_embeds: np.ndarray,
    prompt_position_ids: np.ndarray,
    rope_delta: int,
    eos_ids: set[int],
    max_new_tokens: int,
) -> list[int]:
    """Prefill one token at a time, then greedy-decode up to max_new_tokens.

    decode_step(inputs_embeds [1, s, H], position_ids [3, 1, s], past_len)
    returns logits [1, s, V]. embed_token(id) returns [1, 1, H]. Decode
    positions follow the harness rule: all three MRoPE dims equal
    seq_len + step + rope_delta.
    """
    seq_len = prompt_embeds.shape[1]
    logits = None
    for t in range(seq_len):
        logits = decode_step(prompt_embeds[:, t : t + 1, :], prompt_position_ids[:, :, t : t + 1], t)
    next_id = int(np.argmax(logits[0, -1]))
    generated: list[int] = []
    for step in range(max_new_tokens):
        if next_id in eos_ids:
            break
        generated.append(next_id)
        position = seq_len + step + rope_delta
        position_ids = np.full((3, 1, 1), position, dtype=np.int64)
        logits = decode_step(embed_token(next_id), position_ids, seq_len + step)
        next_id = int(np.argmax(logits[0, -1]))
    return generated


def mrope_positions(
    spatial_merge_size: int,
    input_ids: np.ndarray,
    mm_token_type_ids: np.ndarray,
    image_grid_thw: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Call transformers' Qwen3_5Model.get_rope_index without loading weights.

    The method only reads config values, so a stub stands in for the model.
    Returns position_ids [3, 1, S] and the scalar rope delta for decoding.
    """
    import torch
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    stub = types.SimpleNamespace(
        config=types.SimpleNamespace(
            vision_config=types.SimpleNamespace(spatial_merge_size=spatial_merge_size)
        )
    )
    stub.get_vision_position_ids = types.MethodType(
        Qwen3_5Model.get_vision_position_ids, stub
    )
    position_ids, rope_deltas = Qwen3_5Model.get_rope_index(
        stub,
        input_ids=torch.from_numpy(input_ids),
        mm_token_type_ids=torch.from_numpy(mm_token_type_ids),
        image_grid_thw=torch.from_numpy(image_grid_thw),
    )
    return position_ids.numpy(), int(rope_deltas.item())


def load_sessions(onnx_dir: Path, variants: dict[str, str]) -> dict[str, Any]:
    paths = {
        component: Path(onnx_dir) / "onnx" / graph_filename(component, variant)
        for component, variant in variants.items()
    }
    for component, path in paths.items():
        if not path.is_file():
            raise SystemExit(
                f"Missing graph for {component}={variants[component]}: {path}. "
                "Run builds/onnx.py to export it."
            )
    import onnxruntime

    return {
        component: onnxruntime.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        for component, path in paths.items()
    }


def eos_ids_from_config(model_dir: Path, tokenizer: Any) -> set[int]:
    ids: set[int] = set()
    generation_config = Path(model_dir) / "generation_config.json"
    if generation_config.is_file():
        value = json.loads(generation_config.read_text(encoding="utf-8")).get("eos_token_id")
        if isinstance(value, int):
            ids.add(value)
        elif isinstance(value, list):
            ids.update(int(item) for item in value)
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    return ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--onnx-dir", type=Path, required=True)
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="COMPONENT=VARIANT",
        help="Graph variant per component (decoder, embedding, vision_encoder); "
        "variants: q4f16, fp16, fp32. Repeatable. Default: all q4f16.",
    )
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--max-pixels", type=int, default=2073600)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from huggingface_hub import hf_hub_download
    from transformers import AutoProcessor

    try:
        variants = parse_variants(args.variant)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Graph variants: {variants}", flush=True)

    hs = load_harness()
    items = select_examples(hs, args.subset, args.count)
    if args.max_items is not None:
        items = items[: args.max_items]

    config_path = hf_hub_download(args.model_repo, "config.json", revision=args.revision)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    text_config = config["text_config"]
    hidden_size = int(text_config["hidden_size"])
    image_token_id = int(config["image_token_id"])
    spatial_merge_size = int(config["vision_config"]["spatial_merge_size"])

    processor = AutoProcessor.from_pretrained(args.model_repo, revision=args.revision)
    cap_processor_pixels(processor, args.max_pixels)
    sessions = load_sessions(args.onnx_dir, variants)
    decoder_types = input_types(sessions["decoder"])
    embedding_types = input_types(sessions["embedding"])
    vision_types = input_types(sessions["vision_encoder"])
    feature_dtype = ort_dtype(embedding_types["image_features"])
    eos_ids = eos_ids_from_config(args.onnx_dir, processor.tokenizer)

    def run_embedding(input_ids: np.ndarray, image_features: np.ndarray) -> np.ndarray:
        feeds = cast_feeds(
            embedding_types, {"input_ids": input_ids, "image_features": image_features}
        )
        return run_named(sessions["embedding"], feeds)["inputs_embeds"]

    def embed_token(token_id: int) -> np.ndarray:
        empty_features = np.zeros((0, hidden_size), dtype=feature_dtype)
        return run_embedding(np.array([[token_id]], dtype=np.int64), empty_features)

    def answer_item(example: dict[str, Any]) -> str:
        image_path = hs.load_dataset_image(example)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": image_path},
                    {"type": "text", "text": hs.build_prompt(str(example["instruction"]))},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        input_ids = np.asarray(inputs["input_ids"], dtype=np.int64)
        pixel_values = np.asarray(inputs["pixel_values"])
        grid_thw = np.asarray(inputs["image_grid_thw"], dtype=np.int64)
        mm_token_type_ids = inputs.get("mm_token_type_ids")
        if mm_token_type_ids is None:
            mm_token_type_ids = (input_ids == image_token_id).astype(np.int64)
        else:
            mm_token_type_ids = np.asarray(mm_token_type_ids, dtype=np.int64)

        vision_feeds = cast_feeds(
            vision_types, {"pixel_values": pixel_values, "image_grid_thw": grid_thw}
        )
        image_features = run_named(sessions["vision_encoder"], vision_feeds)["image_features"]
        prompt_embeds = run_embedding(input_ids, np.asarray(image_features, dtype=feature_dtype))
        position_ids, rope_delta = mrope_positions(
            spatial_merge_size, input_ids, mm_token_type_ids, grid_thw
        )

        cache_feeds = initial_cache_feeds(config, decoder_types)

        def decode_step(embeds: np.ndarray, step_positions: np.ndarray, past_len: int) -> np.ndarray:
            feeds = {
                "inputs_embeds": embeds,
                "attention_mask": np.ones((1, past_len + embeds.shape[1]), dtype=np.int64),
                "position_ids": step_positions,
                **cache_feeds,
            }
            outputs = run_named(sessions["decoder"], cast_feeds(decoder_types, feeds))
            update_cache(cache_feeds, outputs, decoder_types)
            return outputs["logits"]

        generated = greedy_generate(
            decode_step,
            embed_token,
            prompt_embeds,
            position_ids,
            rope_delta,
            eos_ids,
            args.max_new_tokens,
        )
        return processor.decode(generated, skip_special_tokens=True)

    records = []
    for index, example in enumerate(items):
        answer = answer_item(example)
        record = score_record(hs, example, answer)
        records.append(record)
        print(
            f"{index + 1}/{len(items)} {record['id']} correct={record['correct']}"
            f" peak_rss_mb={peak_rss_mb():.0f}",
            flush=True,
        )
    write_jsonl(args.out, records)
    report(records)


if __name__ == "__main__":
    main()
