from __future__ import annotations

import io
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import imagehash
import pyarrow.parquet as pq
from PIL import Image

from .adapters.base import IMAGE_SUFFIXES
from .dedupe import BKTree

EXCLUDED_BENCHMARKS = {
    "screenspot_v2",
    "screenspot_pro",
    "osworld_g",
    "venusbench_gd",
    "gui_perturbed",
    "dragon_eval",
}


def build_hashes(root: Path) -> set[int]:
    hashes: set[int] = set()
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in IMAGE_SUFFIXES:
            value = _hash_path(path)
            if value is not None:
                hashes.add(value)
        elif path.suffix == ".parquet":
            hashes.update(_hash_parquet(path))
    return hashes


class Decontaminator:
    def __init__(self, benchmark_hashes: dict[str, set[int]], threshold: int = 4) -> None:
        missing = EXCLUDED_BENCHMARKS - benchmark_hashes.keys()
        empty = {name for name, values in benchmark_hashes.items() if name in EXCLUDED_BENCHMARKS and not values}
        if missing or empty:
            raise ValueError(f"benchmark hashes missing={sorted(missing)} empty={sorted(empty)}")
        self.threshold = threshold
        self.tree = BKTree()
        for values in benchmark_hashes.values():
            for value in values:
                self.tree.add(value)
        self.stats: Counter[str] = Counter()

    def keep(self, item: dict[str, Any]) -> bool:
        self.stats["input"] += 1
        if not item.get("_phash"):
            self.stats["unhashed_dropped"] += 1
            return False
        if self.tree.search(int(item["_phash"], 16), self.threshold):
            self.stats["benchmark_match"] += 1
            return False
        self.stats["kept"] += 1
        return True


def decontaminate(
    records: Iterable[dict[str, Any]], benchmark_hashes: dict[str, set[int]], threshold: int = 4
) -> tuple[Iterator[dict[str, Any]], Counter[str]]:
    decontaminator = Decontaminator(benchmark_hashes, threshold)

    def generate() -> Iterator[dict[str, Any]]:
        for item in records:
            if decontaminator.keep(item):
                yield item

    return generate(), decontaminator.stats


def _hash_path(path: Path) -> int | None:
    try:
        with Image.open(path) as image:
            return int(str(imagehash.phash(image.convert("RGB"))), 16)
    except (OSError, ValueError):
        return None


def _hash_parquet(path: Path) -> set[int]:
    values: set[int] = set()
    parquet = pq.ParquetFile(path)
    image_columns = [
        name for name in parquet.schema_arrow.names if "image" in name.lower() or "screenshot" in name.lower()
    ]
    if not image_columns:
        raise ValueError(f"{path} has no image or screenshot column")
    for batch in parquet.iter_batches(columns=image_columns, batch_size=128):
        for row in batch.to_pylist():
            for value in row.values():
                for image_bytes in _find_bytes(value):
                    try:
                        with Image.open(io.BytesIO(image_bytes)) as image:
                            values.add(int(str(imagehash.phash(image.convert("RGB"))), 16))
                    except (OSError, ValueError):
                        pass
    if not values:
        raise ValueError(f"{path} yielded zero image hashes")
    return values


def _find_bytes(value: Any) -> Iterator[bytes]:
    if isinstance(value, bytes):
        yield value
    elif isinstance(value, dict):
        if isinstance(value.get("bytes"), bytes):
            yield value["bytes"]
        else:
            for child in value.values():
                yield from _find_bytes(child)
    elif isinstance(value, list):
        for child in value:
            yield from _find_bytes(child)

