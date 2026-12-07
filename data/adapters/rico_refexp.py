from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .base import Context, image_payload, record, scale_box


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    box = raw.get("target_bounding_box") or {}
    instruction = (raw.get("prompt") or "").strip()
    values = [box.get("xmin"), box.get("ymin"), box.get("xmax"), box.get("ymax")]
    if not instruction or any(value is None for value in values):
        return
    image_bytes, wh = image_payload(raw.get("image"))
    image_id = raw.get("image_id")
    image_path = f"rico/{image_id}.jpg" if image_id else f"parquet-row-{context.row_index}"
    wh = context.dimensions(image_path, wh, image_bytes)
    if not wh:
        return
    box_values = [float(value) for value in values]
    pixel_box = scale_box(box_values, wh, 1.0) if max(box_values) <= 1 else box_values
    yield record(
        context,
        image_path=image_path,
        image_wh=wh,
        instruction=instruction,
        bbox=pixel_box,
        action="click",
        platform="android",
        image_bytes=image_bytes,
    )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    row_index = 0
    for path in sorted(root.glob("data/train-*.parquet")):
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=256):
            for raw in batch.to_pylist():
                child = Context(**{**context.__dict__, "raw_path": path, "row_index": row_index})
                yield from adapt(raw, child)
                row_index += 1
