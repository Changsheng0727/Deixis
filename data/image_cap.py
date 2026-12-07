from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable, Iterator
from typing import Any

MAX_RECORDS_PER_IMAGE = 8
CAP_SEED = 0
# Boxes with at least this IoU point at the same element.
NEAR_DUPLICATE_IOU = 0.8


class ImageCap:
    """Keeps at most `maximum` records per screenshot, a screenshot being one value of `key`.

    A screenshot over the budget keeps one record per element first, each element
    represented by a seeded random record of it; once every element is kept, the
    remaining records of those elements fill the budget left. A screenshot at or
    under the budget keeps every record.
    """

    def __init__(self, maximum: int = MAX_RECORDS_PER_IMAGE, seed: int = CAP_SEED, key: str = "image_ref") -> None:
        self.maximum = maximum
        self.seed = seed
        self.key = key
        self.emitted: dict[str, int] = {}
        self.stats: Counter[str] = Counter()

    def apply(self, records: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        run: list[dict[str, Any]] = []
        for item in records:
            self.stats["before"] += 1
            if run and item[self.key] != run[0][self.key]:
                yield from self._keep(run)
                run = []
            run.append(item)
        if run:
            yield from self._keep(run)

    def _keep(self, run: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        image = run[0][self.key]
        budget = self.maximum - self.emitted.get(image, 0)
        if budget <= 0:
            return
        if len(run) > budget:
            run = [run[index] for index in sorted(self._choose(run, budget, image))]
        self.emitted[image] = self.emitted.get(image, 0) + len(run)
        self.stats["after"] += len(run)
        yield from run

    def _choose(self, run: list[dict[str, Any]], budget: int, image: str) -> list[int]:
        # One screenshot's sample depends on the seed and its own records, not on
        # what precedes it in the stream.
        rng = random.Random(f"{self.seed}:{image}")
        representatives: list[int] = []
        duplicates: list[int] = []
        for group in _group_elements(run):
            index = rng.choice(group)
            representatives.append(index)
            duplicates.extend(other for other in group if other != index)
        if len(representatives) > budget:
            return rng.sample(representatives, budget)
        return representatives + rng.sample(duplicates, budget - len(representatives))


def _group_elements(run: list[dict[str, Any]]) -> list[list[int]]:
    """Group a screenshot's records by element; each group holds the records' positions in run."""
    groups: list[list[int]] = []
    for index, item in enumerate(run):
        group = next((group for group in groups if _same_element(item, run[group[0]])), None)
        if group is None:
            groups.append([index])
        else:
            group.append(index)
    return groups


def _same_element(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Boxes that overlap enough are one element; so are an equal point or an equal drag."""
    if a["bbox_xyxy"] is not None and b["bbox_xyxy"] is not None:
        return iou(a["bbox_xyxy"], b["bbox_xyxy"]) >= NEAR_DUPLICATE_IOU
    return (a["point"], a["drag_start"], a["drag_end"]) == (b["point"], b["drag_start"], b["drag_end"])


def iou(a: list[float], b: list[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    intersection = max(width, 0) * max(height, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union else 0.0
