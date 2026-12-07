from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Context, iter_jsonl, record

POSITION = re.compile(r"<([^>]+)>")


def _values(text: Any) -> list[float]:
    if not isinstance(text, str):
        return []
    match = POSITION.search(text)
    if not match:
        return []
    try:
        return [float(value) for value in match.group(1).split(",")]
    except ValueError:
        return []


def _dimensions(abs_position: list[float], rel_position: list[float]) -> tuple[int, int] | None:
    """Screen size from abs_position = rel_position * size, exact up to float error."""
    if len(abs_position) != 4 or len(rel_position) != 4:
        return None
    size = []
    for axis in (0, 1):
        ratios = [
            abs_position[index] / rel_position[index]
            for index in (axis, axis + 2)
            if rel_position[index] > 0
        ]
        if not ratios:
            return None
        size.append(round(ratios[0]))
    return (size[0], size[1]) if all(size) else None


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    if raw.get("task") != "bbox2function":
        return
    image = raw.get("image")
    box = _values(raw.get("abs_position"))
    wh = _dimensions(box, _values(raw.get("rel_position")))
    instruction = (raw.get("text") or "").strip()
    if not image or not wh or len(box) != 4 or not instruction:
        return
    yield record(
        context,
        image_path=f"CAGUI_grounding/images/cap/{Path(image).name}",
        image_wh=wh,
        instruction=instruction,
        bbox=[float(value) for value in box],
        action="click",
        platform="mobile",
        lang="zh",
        raw_id=f"cagui-{raw.get('id')}",
    )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    path = root / "CAGUI_grounding/code/cap.jsonl"
    child = Context(**{**context.__dict__, "raw_path": path})
    for raw in iter_jsonl(path):
        yield from adapt(raw, child)
