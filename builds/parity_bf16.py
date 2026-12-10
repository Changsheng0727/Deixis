"""Answer the parity items with the bf16 checkpoint through transformers on CPU.

This is the PyTorch reference of the ONNX parity matrix: same items, prompt,
pixel cap, and harness scoring as parity_onnx.py, but the bf16 weights run on
transformers/PyTorch CPU instead of the exported graphs. Comparing it with
the uncapped vLLM bf16 rows isolates the pixel-cap effect; comparing the ONNX
variants with it isolates the graph and quantization effect. torch and
transformers are imported inside main so the module stays importable without
them.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from parity_harness import (
    load_harness,
    report,
    score_record,
    select_examples,
    write_jsonl,
)
from parity_onnx import cap_processor_pixels, peak_rss_mb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--max-pixels", type=int, default=2073600)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    hs = load_harness()
    items = select_examples(hs, args.subset, args.count)
    if args.max_items is not None:
        items = items[: args.max_items]

    processor = AutoProcessor.from_pretrained(args.model_repo, revision=args.revision)
    cap_processor_pixels(processor, args.max_pixels)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model_repo, revision=args.revision, dtype=torch.bfloat16
    )
    model.eval()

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
        prompt_length = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False
            )
        return processor.decode(output_ids[0, prompt_length:], skip_special_tokens=True)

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
