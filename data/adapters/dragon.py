from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Context, center, record


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    image_id = raw.get("image_id")
    domain = raw.get("domain")
    start = raw.get("start_bbox")
    end = raw.get("end_bbox")
    if not image_id or not domain or not start or not end or not raw.get("intent"):
        return
    image_path = f"train/{domain}/images/{image_id}.jpg"
    wh = context.dimensions(image_path)
    if not wh:
        return
    yield record(
        context,
        image_path=image_path,
        image_wh=wh,
        instruction=raw["intent"],
        drag_start=center(start),
        drag_end=center(end),
        action="drag",
        app=domain,
        platform="desktop",
        raw_id=f"{domain}:{image_id}:{raw['intent']}",
    )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    for path in root.glob("train/*/tasks/*.json"):
        if path.name.startswith("._"):
            continue
        child = Context(**{**context.__dict__, "raw_path": path})
        raw = json.loads(path.read_text())
        for item in raw if isinstance(raw, list) else [raw]:
            yield from adapt(item, child)

