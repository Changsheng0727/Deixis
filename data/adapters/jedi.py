from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..filter import MAX_CLICK_INSTRUCTION
from .base import Context, iter_jsonl, record

RESOLUTION = re.compile(r"resolution is (\d+)x(\d+)", re.IGNORECASE)
TOOL_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
BOX = re.compile(
    r"\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\)"
)
KV_BOX = re.compile(
    r"x\s*=\s*([0-9.]+)\s+y\s*=\s*([0-9.]+)\s+w\s*=\s*([0-9.]+)\s+h\s*=\s*([0-9.]+)"
)
CSV_BOX = re.compile(
    r"^\s*(?:x\s*,\s*y\s*,\s*w\s*,\s*h\s*:\s*)?([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*$"
)
# os_layout human turns embed an element description in a template, for example
# "Location and arrangement of this This is a button, ...:". The short
# instruction is the embedded description; the full text is a describe_ground.
DESC_SENTENCE = re.compile(
    r"(This is an? .+?\.|The element is an? .+?\.|This element is an? .+?\.)(?=[':\s]|$)"
)
DESC_PREFIX = re.compile(r"^(?:This is|The element is|This element is) ")
LABEL = re.compile(
    r"\b(?:this|the|This|The) ([A-Z][A-Za-z]+(?: [A-Za-z]+){0,4}?)"
    r"(?:'s|\.|:| (?=works|is|can|allows|serves|looks|has|does))"
)
GLITCH = re.compile(r"\b([Tt]his|[Tt]he) (?:This element|The element|This) is (?:an?|the) ")


def short_instruction(text: str) -> str | None:
    match = DESC_SENTENCE.search(text)
    if match:
        return DESC_PREFIX.sub("", match.group(1)).strip()
    match = LABEL.search(text)
    if match:
        return match.group(1).strip()
    return None


def instructions(human: str) -> tuple[str | None, str | None]:
    """Split a human turn into (click instruction, describe_ground instruction)."""
    short = short_instruction(human)
    long_text = GLITCH.sub(r"\1 ", human)
    if short is None and len(long_text) <= MAX_CLICK_INSTRUCTION:
        short = long_text
    if short is not None and len(long_text) <= MAX_CLICK_INSTRUCTION:
        long_text = None
    return short, long_text


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    messages = raw.get("conversations", [])
    system = next((m.get("value", "") for m in messages if m.get("from") == "system"), "")
    match = RESOLUTION.search(system)
    explicit = (int(match.group(1)), int(match.group(2))) if match else None
    image_path = raw.get("image") or raw.get("image_id")
    if not image_path:
        return
    wh = context.dimensions(image_path, explicit)
    if not wh:
        return

    def emit(action: str, instruction: str, **geometry: Any) -> dict[str, Any]:
        return record(
            context,
            image_path=image_path,
            image_wh=wh,
            instruction=instruction,
            action=action,
            platform="desktop",
            **geometry,
        )

    human = ""
    for message in messages:
        if message.get("from") == "human":
            human = message.get("value", "").replace("<image>", "").strip()
        elif message.get("from") == "gpt" and human:
            click_instruction, describe_instruction = instructions(human)
            emitted = False
            for call_match in TOOL_CALL.finditer(message.get("value", "")):
                call = json.loads(call_match.group(1))
                arguments = call.get("arguments", {})
                coordinate = arguments.get("coordinate")
                action = arguments.get("action", "click")
                if coordinate and action in {"left_click", "right_click", "double_click"}:
                    point = [float(v) for v in coordinate]
                    if click_instruction:
                        yield emit(action, click_instruction, point=point)
                    if describe_instruction:
                        yield emit("describe_ground", describe_instruction, point=point)
                    emitted = True
            value = message.get("value", "")
            box_match = BOX.search(value) or KV_BOX.search(value) or CSV_BOX.search(value)
            if not emitted and box_match:
                x, y, width, height = [float(value) for value in box_match.groups()]
                bbox = [x, y, x + width, y + height]
                if click_instruction:
                    yield emit("click", click_instruction, bbox=bbox)
                if describe_instruction:
                    yield emit("describe_ground", describe_instruction, bbox=bbox)
            human = ""


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    for path in root.rglob("*.jsonl"):
        child = Context(**{**context.__dict__, "raw_path": path})
        for raw in iter_jsonl(path):
            yield from adapt(raw, child)

