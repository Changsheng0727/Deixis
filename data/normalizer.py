from __future__ import annotations

import hashlib
import io
import multiprocessing
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import imagehash
from PIL import Image

from .adapters import ADAPTERS
from .adapters.base import Context
from .image_cap import ImageCap

BATCH_SIZE = 256


def encode_stored_image(rgb: Image.Image) -> tuple[str, bytes]:
    """The stored form of a decoded RGB image: its pixel sha256 and WebP quality 90 bytes."""
    width, height = rgb.size
    digest = hashlib.sha256(f"{width}x{height}:".encode() + rgb.tobytes()).hexdigest()
    buffer = io.BytesIO()
    rgb.save(buffer, "WEBP", quality=90)
    return digest, buffer.getvalue()


def process_image(payload: tuple[str | None, bytes | None]) -> tuple[str, str, bytes, tuple[int, int]] | None:
    """Decode one image and return (phash, pixel sha256, webp bytes, size)."""
    path, data = payload
    try:
        if data:
            image = Image.open(io.BytesIO(data))
        elif path:
            image = Image.open(path)
        else:
            return None
        with image:
            rgb = image.convert("RGB")
            phash = str(imagehash.phash(rgb))
            digest, webp = encode_stored_image(rgb)
            return phash, digest, webp, rgb.size
    except (OSError, ValueError):
        return None


def normalize_source(
    source: dict[str, Any],
    root: Path,
    candidate_limit: int | None = None,
    workers: int = 8,
    image_cap: ImageCap | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield a source's records, at most `candidate_limit` of them after the per-image cap."""
    adapter = ADAPTERS[source["adapter"]]
    context = Context(
        source=source["name"],
        repo_id=source.get("repo_id"),
        revision=source.get("revision"),
        root=root,
        fetch_missing=source.get("fetch_missing_images", False),
        image_repo_id=source.get("image_repo_id"),
        image_revision=source.get("image_revision"),
    )
    # spawn, not fork: the job process already ran threaded Hub downloads, and
    # forking a multi-threaded process can deadlock the workers
    pool = (
        ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        if workers > 1
        else None
    )
    count = 0

    def flush(batch: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        nonlocal count
        refs: list[str] = []
        payloads: list[tuple[str | None, bytes | None]] = []
        for item in batch:
            if item["image_ref"] not in refs:
                refs.append(item["image_ref"])
                payloads.append((item.get("_image_path"), item.get("_image_bytes")))
        results = pool.map(process_image, payloads) if pool else map(process_image, payloads)
        cache = dict(zip(refs, results))
        for item in batch:
            result = cache.get(item["image_ref"])
            if result is None:
                continue
            phash, sha, webp, wh = result
            item["_phash"] = phash
            item["image_sha"] = sha
            item["image_wh"] = [wh[0], wh[1]]
            item["_image_webp"] = webp
            item.pop("_image_bytes", None)
            item.pop("_image_path", None)
            yield item
            count += 1
            if candidate_limit is not None and count >= candidate_limit:
                return

    try:
        batch: list[dict[str, Any]] = []
        # The cap runs before the image work, and candidate_limit counts capped records.
        stream = (image_cap or ImageCap()).apply(adapter.iter_records(root, context))
        for item in stream:
            batch.append(item)
            if len(batch) >= BATCH_SIZE:
                yield from flush(batch)
                batch = []
                if candidate_limit is not None and count >= candidate_limit:
                    return
        if batch:
            yield from flush(batch)
    finally:
        if pool:
            pool.shutdown()


def record_phash(item: dict[str, Any]) -> str | None:
    result = process_image((item.get("_image_path"), item.get("_image_bytes")))
    return result[0] if result else None
