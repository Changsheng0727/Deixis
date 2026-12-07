from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .base import Context, record


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    image = raw.get("image")
    image_bytes = image.get("bytes") if isinstance(image, dict) else None
    image_path = raw.get("image_id") or f"parquet-row-{context.row_index}"
    size = raw.get("image_size", "").lower().split("x")
    if len(size) != 2:
        return
    wh = (int(size[0]), int(size[1]))
    box = raw.get("unnormalized_box")
    instruction = raw.get("func") or raw.get("answer")
    if not box or not instruction:
        return
    yield record(
        context,
        image_path=image_path,
        image_wh=wh,
        instruction=instruction,
        bbox=[float(value) for value in box],
        action="explain",
        app=raw.get("source"),
        platform=raw.get("device"),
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

