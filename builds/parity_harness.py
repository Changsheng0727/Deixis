"""Shared helpers for the Colab parity runners.

The runners answer parity items with an exported build and score the answers
with the harness's own prompt, parser, and hit rule, so a parity difference
comes from the build, not from the scoring. Everything here runs on Colab;
only stdlib and the harness module are imported at module level.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_harness(repo_root: Path = REPO_ROOT) -> Any:
    """Import harness/eval_screenspot_pro.py (stdlib-only at module level)."""
    harness_dir = str(Path(repo_root) / "harness")
    if harness_dir not in sys.path:
        sys.path.insert(0, harness_dir)
    import eval_screenspot_pro

    return eval_screenspot_pro


def select_examples(hs: Any, subset_path: Path, count: int) -> list[dict[str, Any]]:
    """Return the harness annotation rows for the parity ids, in id order."""
    from parity_items import select_ids

    ids = select_ids(subset_path, count)
    examples = {str(example["id"]): example for example in hs.load_screenspot_examples()}
    missing = [item_id for item_id in ids if item_id not in examples]
    if missing:
        raise RuntimeError(f"Annotations miss parity ids such as {missing[0]}.")
    return [examples[item_id] for item_id in ids]


def score_record(hs: Any, example: dict[str, Any], raw_answer: str) -> dict[str, Any]:
    """Score one raw answer with the harness rule and shape it for parity.py."""
    point = hs.parse_answer(raw_answer)
    normalized = hs.holo_point_to_normalized(point)
    correct = hs.hit_test(normalized, example["bbox"], example["img_size"])
    return {
        "id": str(example["id"]),
        "img_filename": str(example["img_filename"]),
        "holo_point_0_1000": list(point) if isinstance(point, tuple) else None,
        "prediction_normalized": list(normalized) if normalized else None,
        "raw_answer": raw_answer,
        "correct": bool(correct),
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def report(records: list[dict[str, Any]]) -> None:
    hits = sum(int(record["correct"]) for record in records)
    print(f"PARITY hits={hits}/{len(records)}", flush=True)
