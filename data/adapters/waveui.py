from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .base import Context, image_payload, record

LANGS = {
    "chinese": "zh",
    "dutch": "nl",
    "english": "en",
    "french": "fr",
    "german": "de",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "portuguese": "pt",
    "russian": "ru",
    "spanish": "es",
    "turkish": "tr",
}


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    box = raw.get("bbox")
    instruction = (raw.get("name") or raw.get("description") or raw.get("instruction") or "").strip()
    if not box or not instruction:
        return
    image_bytes, wh = image_payload(raw.get("image"))
    resolution = raw.get("resolution")
    image_path = f"parquet-row-{context.row_index}"
    wh = context.dimensions(image_path, wh, image_bytes)
    if not wh and resolution and len(resolution) == 2:
        wh = (int(resolution[0]), int(resolution[1]))
    if not wh:
        return
    yield record(
        context,
        image_path=image_path,
        image_wh=wh,
        instruction=instruction,
        bbox=[float(value) for value in box],
        action="click",
        platform=raw.get("platform"),
        lang=LANGS.get((raw.get("language") or "").lower(), "en"),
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
