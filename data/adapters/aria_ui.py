from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Context, iter_json_array, record


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    image_path = raw.get("img_file") or raw.get("image")
    if not image_path:
        return
    wh = context.dimensions(image_path)
    if not wh:
        return
    for element in raw.get("elements", []):
        position = element.get("position (top-left x&y)")
        size = element.get("size (w&h)")
        if not position or not size:
            continue
        x, y = position
        width, height = size
        box = [float(x), float(y), float(x + width), float(y + height)]
        instructions = element.get("instructions") or [element.get("element_caption")]
        for instruction in instructions:
            if instruction:
                yield record(
                    context,
                    image_path=image_path,
                    image_wh=wh,
                    instruction=instruction,
                    bbox=box,
                    action="click",
                    app=element.get("class") or None,
                    platform="linux",
                    raw_id=f"{image_path}:{element.get('id')}:{instruction}",
                )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    for path in root.glob("desktop/aria_ui_desktop_fix*.json"):
        child = Context(**{**context.__dict__, "raw_path": path})
        for raw in iter_json_array(path):
            yield from adapt(raw, child)

