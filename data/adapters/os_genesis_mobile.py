from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Context, iter_jsonl, record

ACTION = re.compile(r"action:\s*(\{.*)", re.DOTALL)
THOUGHT = re.compile(r"Low-level thought:\s*(.+?)\s*action:", re.DOTALL)
POINT_ACTIONS = {"click", "long_press"}


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    image_path = raw.get("image")
    if not image_path:
        return
    gpt = next(
        (message.get("value", "") for message in raw.get("conversations", []) if message.get("from") == "gpt"),
        "",
    )
    match = ACTION.search(gpt)
    if not match:
        return
    try:
        action = json.loads(match.group(1))
    except json.JSONDecodeError:
        return
    if action.get("action_type") not in POINT_ACTIONS:
        return
    x, y = action.get("x"), action.get("y")
    thought = THOUGHT.search(gpt)
    instruction = thought.group(1).strip() if thought else ""
    if x is None or y is None or not instruction:
        return
    wh = context.dimensions(image_path)
    if not wh:
        return
    yield record(
        context,
        image_path=image_path,
        image_wh=wh,
        instruction=instruction,
        point=[float(x), float(y)],
        action=action["action_type"],
        platform="android",
        raw_id=raw.get("id"),
    )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    for path in sorted(root.glob("os_genesis_*_training_data.jsonl")):
        child = Context(**{**context.__dict__, "raw_path": path})
        for raw in iter_jsonl(path):
            yield from adapt(raw, child)
