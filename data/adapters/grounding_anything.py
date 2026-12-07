from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Context, image_payload, iter_jsonl, record

MOVE = re.compile(r"pyautogui\.moveTo\(x=(x\d+),\s*y=(y\d+)\)")
DRAG = re.compile(r"pyautogui\.dragTo\(x=(x\d+),\s*y=(y\d+)")
CLICK = re.compile(r"pyautogui\.click\(x=(x\d+),\s*y=(y\d+)")


def _point(match: re.Match[str], cmap: dict[str, Any]) -> list[float] | None:
    x, y = cmap.get(match.group(1)), cmap.get(match.group(2))
    if x is None or y is None:
        return None
    return [float(x), float(y)]


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    instruction = (raw.get("prompt") or "").strip()
    response = raw.get("response") or ""
    cmap = raw.get("coordinate_map") or {}
    if not instruction or not cmap or raw.get("abs") is False:
        return
    file_name = raw.get("file_name")
    image_path = f"train/{file_name}" if file_name else f"parquet-row-{context.row_index}"
    image_bytes, wh = image_payload(raw.get("image"))
    wh = context.dimensions(image_path, wh, image_bytes)
    if not wh:
        return
    move, drag = MOVE.search(response), DRAG.search(response)
    if move and drag:
        start, end = _point(move, cmap), _point(drag, cmap)
        if start and end:
            yield record(
                context,
                image_path=image_path,
                image_wh=wh,
                instruction=instruction,
                drag_start=start,
                drag_end=end,
                action="drag",
                image_bytes=image_bytes,
            )
        return
    click = CLICK.search(response)
    if click:
        point = _point(click, cmap)
        if point:
            yield record(
                context,
                image_path=image_path,
                image_wh=wh,
                instruction=instruction,
                point=point,
                action="click",
                image_bytes=image_bytes,
            )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    path = root / "train/metadata.jsonl"
    child = Context(**{**context.__dict__, "raw_path": path})
    for raw in iter_jsonl(path):
        yield from adapt(raw, child)
