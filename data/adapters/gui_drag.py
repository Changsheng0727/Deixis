from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Context, iter_json_array, record

RESOLUTION = re.compile(r"resolution is (\d+)x(\d+)", re.IGNORECASE)
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    images = raw.get("images", [])
    if not images:
        return
    image_path = images[0]
    messages = raw.get("conversations", [])
    system = next((message.get("value", "") for message in messages if message.get("from") == "system"), "")
    size_match = RESOLUTION.search(system)
    explicit = (int(size_match.group(1)), int(size_match.group(2))) if size_match else None
    wh = context.dimensions(image_path, explicit)
    if not wh:
        return
    instruction = ""
    for message in messages:
        if message.get("from") == "human":
            instruction = message.get("value", "").replace("<image>", "").strip()
            continue
        if message.get("from") != "gpt" or not instruction:
            continue
        start = None
        for match in TOOL_CALL.finditer(message.get("value", "")):
            call = json.loads(match.group(1))
            arguments = call.get("arguments", {})
            coordinate = arguments.get("coordinate")
            if not coordinate:
                continue
            if arguments.get("action") == "left_click":
                start = [float(value) for value in coordinate]
            elif arguments.get("action") == "left_click_drag" and start:
                yield record(
                    context,
                    image_path=image_path,
                    image_wh=wh,
                    instruction=instruction,
                    drag_start=start,
                    drag_end=[float(value) for value in coordinate],
                    action="drag",
                    platform="desktop",
                )
                break
        instruction = ""


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    path = root / "data_resized.json"
    child = Context(**{**context.__dict__, "raw_path": path})
    for raw in iter_json_array(path):
        yield from adapt(raw, child)

