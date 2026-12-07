from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .base import Context, image_payload, record

CLICKS = {"click", "right click", "double click"}


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    action_type = (raw.get("action_type") or "").lower()
    instruction = (raw.get("action_narration") or "").strip()
    start = raw.get("start_position")
    end = raw.get("end_position")
    if not instruction or not start or start[0] < 0 or start[1] < 0:
        return
    image_bytes, wh = image_payload(raw.get("screenshot_start"))
    image_path = f"parquet-row-{context.row_index}"
    wh = context.dimensions(image_path, wh, image_bytes)
    if not wh:
        return
    if action_type in CLICKS:
        yield record(
            context,
            image_path=image_path,
            image_wh=wh,
            instruction=instruction,
            point=[float(start[0]), float(start[1])],
            action="click",
            app=raw.get("app"),
            platform="desktop",
            image_bytes=image_bytes,
        )
    elif action_type == "drag" and end and end[0] >= 0 and end[1] >= 0:
        yield record(
            context,
            image_path=image_path,
            image_wh=wh,
            instruction=instruction,
            drag_start=[float(start[0]), float(start[1])],
            drag_end=[float(end[0]), float(end[1])],
            action="drag",
            app=raw.get("app"),
            platform="desktop",
            image_bytes=image_bytes,
        )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    row_index = 0
    for path in sorted(root.glob("data/*.parquet")):
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=256):
            for raw in batch.to_pylist():
                child = Context(**{**context.__dict__, "raw_path": path, "row_index": row_index})
                yield from adapt(raw, child)
                row_index += 1
