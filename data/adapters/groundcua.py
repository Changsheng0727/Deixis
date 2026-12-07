from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Context, iter_json_array, record


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    image_path = raw.get("image_path")
    box = raw.get("bbox")
    instruction = raw.get("text") or raw.get("category")
    if not image_path or not box or not instruction:
        return
    image_path = f"images/{image_path}"
    wh = context.dimensions(image_path)
    if not wh:
        return
    app = Path(image_path).parent.name
    yield record(
        context,
        image_path=image_path,
        image_wh=wh,
        instruction=instruction,
        bbox=[float(value) for value in box],
        action="click",
        app=app,
        platform="desktop",
        raw_id=raw.get("id"),
    )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    for path in root.glob("data/**/*.json"):
        child = Context(**{**context.__dict__, "raw_path": path})
        for raw in iter_json_array(path):
            yield from adapt(raw, child)

