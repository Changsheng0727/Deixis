from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .base import Context, image_payload, record, scale_box


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    box = raw.get("bbox")
    instruction = (raw.get("instruction") or "").strip()
    if not box or not instruction:
        return
    image_bytes, wh = image_payload(raw.get("image"))
    image_path = raw.get("image_url") or f"parquet-row-{context.row_index}"
    wh = context.dimensions(image_path, wh, image_bytes)
    if not wh:
        return
    pixel_box = scale_box(box, wh, 1.0) if max(box) <= 1 else [float(value) for value in box]
    yield record(
        context,
        image_path=image_path,
        image_wh=wh,
        instruction=instruction,
        bbox=pixel_box,
        action="click",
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
