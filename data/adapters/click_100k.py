from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .base import Context, record


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    image_path = raw.get("image_path") or f"parquet-row-{context.row_index}"
    image = (raw.get("images") or [None])[0]
    image_bytes = image.get("bytes") if isinstance(image, dict) else None
    wh = (int(raw["image_width"]), int(raw["image_height"]))
    prompt = raw.get("easyr1_prompt", "")
    instruction = prompt.rsplit("<image>", 1)[-1].strip()
    if instruction.lower().startswith("tap on "):
        instruction = instruction[7:]
    box = raw.get("bbox")
    if not instruction or not box:
        return
    yield record(
        context,
        image_path=image_path,
        image_wh=wh,
        instruction=instruction,
        bbox=[float(value) for value in box],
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

