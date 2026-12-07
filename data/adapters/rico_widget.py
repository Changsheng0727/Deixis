from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .base import Context, image_payload, record, scale_box


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    box = raw.get("bbox")
    captions = [caption.strip() for caption in raw.get("captions") or [] if caption and caption.strip()]
    if not box or not captions:
        return
    image_bytes, wh = image_payload(raw.get("image"))
    image_path = raw.get("file_name") or f"parquet-row-{context.row_index}"
    wh = context.dimensions(image_path, wh, image_bytes)
    if not wh:
        return
    pixel_box = scale_box(box, wh, 1.0) if max(box) <= 1 else [float(value) for value in box]
    for caption in captions:
        yield record(
            context,
            image_path=image_path,
            image_wh=wh,
            instruction=caption,
            bbox=pixel_box,
            action="click",
            app=raw.get("app_package_name"),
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
