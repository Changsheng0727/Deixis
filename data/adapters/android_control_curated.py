from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Context, iter_json_array, record


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    image_path = raw.get("image")
    instruction = raw.get("instruction")
    point = raw.get("gt_coordinate")
    box = raw.get("gt_min_bbox") or raw.get("gt_max_bbox")
    if not image_path or not instruction or not point:
        return
    wh = context.dimensions(image_path)
    if not wh:
        return
    action = raw.get("gt_action", "click")
    # Curated long_press boxes cover over 5 percent of the screen and would be
    # dropped by the area filter, so long_press is emitted as a point.
    if action == "long_press":
        box = None
    yield record(
        context,
        image_path=image_path,
        image_wh=wh,
        instruction=instruction,
        bbox=[float(value) for value in box] if box else None,
        point=None if box else [float(value) for value in point],
        action=action,
        platform="android",
        raw_id=f"{image_path}:{instruction}",
    )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    path = root / "benchmark_resource/android_control_low_bbox.json"
    child = Context(**{**context.__dict__, "raw_path": path})
    for raw in iter_json_array(path):
        yield from adapt(raw, child)

