from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Context, iter_json_array, record, scale_box


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    image_path = raw.get("img_filename") or raw.get("image") or raw.get("image_path")
    if not image_path:
        return
    wh = context.dimensions(image_path)
    if not wh:
        return
    for element in raw.get("elements", [raw]):
        box = element.get("bbox")
        instruction = element.get("instruction") or element.get("text")
        if not box or not instruction:
            continue
        pixel_box = scale_box(box, wh, 1.0) if max(box) <= 1 else [float(v) for v in box]
        yield record(
            context,
            image_path=image_path,
            image_wh=wh,
            instruction=instruction,
            bbox=pixel_box,
            action="click",
            platform=_platform(context.raw_path),
        )


def _platform(path: Path | None) -> str | None:
    text = str(path or "").lower()
    for platform in ("linux", "macos", "windows", "mobile", "web"):
        if platform in text:
            return platform
    return None


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    for path in root.rglob("*.json"):
        if path.name == "prompts.json":
            continue
        child = Context(**{**context.__dict__, "raw_path": path})
        for raw in iter_json_array(path):
            yield from adapt(raw, child)

