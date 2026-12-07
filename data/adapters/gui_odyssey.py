from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Context, record


def _point(value: Any) -> list[float] | None:
    if not (isinstance(value, list) and len(value) == 2):
        return None
    x, y = value
    if not all(isinstance(coordinate, (int, float)) for coordinate in (x, y)):
        return None
    return [float(x), float(y)]


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    episode = raw.get("episode_id")
    device = raw.get("device_info", {})
    wh = (int(device.get("w", 0)), int(device.get("h", 0)))
    if not episode or min(wh) <= 0:
        return
    apps = raw.get("task_info", {}).get("app", [])
    app = ", ".join(apps) if isinstance(apps, list) else apps
    for step in raw.get("steps", []):
        action = step.get("action", "").lower()
        instruction = step.get("low_level_instruction")
        image_path = f"screenshots/{step.get('screenshot')}"
        if not instruction or not step.get("screenshot"):
            continue
        # sam2_bbox and info hold absolute screenshot pixels, not 0-1000 coordinates
        bbox = None
        point = None
        drag_start = None
        drag_end = None
        if step.get("sam2_bbox"):
            bbox = [float(value) for value in step["sam2_bbox"]]
        info = step.get("info")
        if action in {"click", "long_press"} and isinstance(info, list) and info:
            if bbox is None:
                point = _point(info[0] if isinstance(info[0], list) else info)
        elif action == "scroll" and isinstance(info, list) and len(info) >= 2:
            drag_start = _point(info[0])
            drag_end = _point(info[1])
        if not any((bbox, point, drag_start)):
            continue
        yield record(
            context,
            image_path=image_path,
            image_wh=wh,
            instruction=instruction,
            bbox=bbox,
            point=point,
            drag_start=drag_start,
            drag_end=drag_end,
            action=action,
            app=app,
            platform="android",
            raw_id=f"{episode}:{step.get('step')}",
        )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    split_path = root / "splits/app_split.json"
    allowed = None
    if split_path.exists():
        split = json.loads(split_path.read_text())
        train = split.get("train") or split.get("training")
        if train:
            allowed = {str(value).removesuffix(".json") for value in train}
    raws: list[dict[str, Any]] = []
    needed: set[str] = set()
    for path in root.glob("annotations/*.json"):
        if allowed is not None and path.stem not in allowed:
            continue
        raw = json.loads(path.read_text())
        raws.append(raw)
        for step in raw.get("steps", []):
            if step.get("screenshot"):
                needed.add(step["screenshot"])
    if needed and context.fetch_missing and context.image_repo_id:
        index = context.remote_index()
        repo_paths = {index[name] for name in needed if name in index}
        context.bulk_fetch(repo_paths)
        context.resolved_images.update({f"screenshots/{name}": index[name] for name in needed if name in index})
        context.fetch_missing = False
    for raw in raws:
        yield from adapt(raw, context)
