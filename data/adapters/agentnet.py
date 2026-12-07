from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from .base import Context, iter_jsonl, record, scale_point

COORDINATE = re.compile(
    r"(?:click|moveTo|mouseDown)\s*\(\s*x\s*=\s*([0-9.]+)\s*,\s*y\s*=\s*([0-9.]+)",
    re.IGNORECASE,
)


def adapt(
    raw: dict[str, Any],
    context: Context,
    provider: dict[tuple[str, int], dict[str, Any]] | None = None,
) -> Iterator[dict[str, Any]]:
    platform = "linux" if "ubuntu" in str(context.raw_path).lower() else "desktop"
    for step in raw.get("traj", []):
        value = step.get("value", {})
        if not value.get("last_step_correct", True) or value.get("last_step_redundant", False):
            continue
        image_path = step.get("image")
        instruction = value.get("action")
        match = COORDINATE.search(value.get("code", ""))
        if not image_path or not instruction or not match:
            continue
        supplied = (provider or {}).get((str(raw.get("task_id")), int(step.get("index", 0))))
        image = supplied.get("image") if supplied else None
        image_bytes = image.get("bytes") if isinstance(image, dict) else None
        wh = context.dimensions(image_path, image_bytes=image_bytes)
        if not wh:
            continue
        coordinates = [float(match.group(1)), float(match.group(2))]
        point = scale_point(coordinates, wh, 1.0) if max(coordinates) <= 1 else coordinates
        yield record(
            context,
            image_path=image_path,
            image_wh=wh,
            instruction=instruction,
            point=point,
            action="click",
            app=supplied.get("application_name") if supplied else None,
            platform=supplied.get("os", platform) if supplied else platform,
            raw_id=f"{raw.get('task_id')}:{step.get('index')}",
            image_bytes=image_bytes,
        )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    provider: dict[tuple[str, int], dict[str, Any]] = {}
    for path in root.glob("_supplemental/data/*.parquet"):
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                provider[(str(row["task_id"]), int(row["step"]))] = row
    for path in root.glob("agentnet_*.jsonl"):
        child = Context(**{**context.__dict__, "raw_path": path})
        for raw in iter_jsonl(path):
            yield from adapt(raw, child, provider)

