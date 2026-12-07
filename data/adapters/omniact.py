from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Context, record

TASK = re.compile(r"Task:\s*(.+)")
COORD = re.compile(r"pyautogui\.(?:click|moveTo)\(\s*([\d.]+)\s*,\s*([\d.]+)\s*\)")
TASK_NAME = re.compile(r"task_(\d+)\.\d+\.txt")
SCREEN = re.compile(r"screen_?(\d+)")


def _screen_file(directory: Path, screen: str, suffix: str) -> Path | None:
    """The screenN / screen_N file for one screen number in an app directory."""
    if not directory.is_dir():
        return None
    for candidate in sorted(directory.iterdir()):
        match = SCREEN.search(candidate.name)
        if match and match.group(1) == screen and candidate.name.endswith(suffix):
            return candidate
    return None


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    root = context.root
    task_rel = raw.get("task")
    if not root or not task_rel:
        return
    task_path = root / task_rel
    parts = Path(task_rel).parts
    name_match = TASK_NAME.search(task_path.name)
    if not task_path.is_file() or not name_match or len(parts) < 5:
        return
    text = task_path.read_text(encoding="utf-8", errors="replace")
    task_match = TASK.search(text)
    coord = COORD.search(text)
    if not task_match or not coord:
        return
    instruction = task_match.group(1).strip()
    point = (float(coord.group(1)), float(coord.group(2)))
    platform, app, screen = parts[2], parts[3], name_match.group(1)
    box_path = _screen_file(root / "data/metadata" / platform / "boxes" / app, screen, ".json")
    image_path = _screen_file(root / "data/data" / platform / app, screen, ".png")
    if not box_path or not image_path:
        return
    containing = []
    for element in json.loads(box_path.read_text()).values():
        top_left, bottom_right = element.get("top_left"), element.get("bottom_right")
        if not top_left or not bottom_right:
            continue
        if top_left[0] <= point[0] <= bottom_right[0] and top_left[1] <= point[1] <= bottom_right[1]:
            containing.append((top_left, bottom_right))
    if not containing:
        return
    top_left, bottom_right = min(
        containing, key=lambda box: (box[1][0] - box[0][0]) * (box[1][1] - box[0][1])
    )
    image_rel = image_path.relative_to(root).as_posix()
    wh = context.dimensions(image_rel)
    if not wh:
        return
    yield record(
        context,
        image_path=image_rel,
        image_wh=wh,
        instruction=instruction,
        bbox=[float(top_left[0]), float(top_left[1]), float(bottom_right[0]), float(bottom_right[1])],
        action="click",
        app=app,
        platform=platform,
        raw_id=f"omniact-{raw.get('id')}",
    )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    path = root / "train.json"
    split = json.loads(path.read_text())
    child = Context(**{**context.__dict__, "raw_path": path})
    for key, entry in split.items():
        yield from adapt({"id": key, "task": entry.get("task")}, child)
