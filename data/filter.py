from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from math import isfinite
from typing import Any

MAX_CLICK_INSTRUCTION = 300
TEMPLATE_MARKER = re.compile(
    r"<\s*/?\s*(?:image|tool_call|box|ref|action|im_start|im_end)\s*>|<\|[^|]*\|>|\{\{[^}]*\}\}"
)
REPEATED_WORD = re.compile(r"\b([A-Za-z]{2,}) \1\b", re.IGNORECASE)


def filter_records(
    records: Iterable[dict[str, Any]], cap_per_source: int = 50_000
) -> tuple[Iterator[dict[str, Any]], dict[str, dict[str, int]]]:
    stats: dict[str, Counter[str]] = defaultdict(Counter)
    accepted: Counter[str] = Counter()

    def generate() -> Iterator[dict[str, Any]]:
        for item in records:
            source = item["source"]
            stats[source]["input"] += 1
            if not valid_geometry(item):
                stats[source]["malformed"] += 1
                continue
            if box_too_large(item):
                stats[source]["large_box"] += 1
                continue
            problem = instruction_problem(item)
            if problem:
                stats[source][problem] += 1
                continue
            if accepted[source] >= cap_per_source:
                stats[source]["over_cap"] += 1
                continue
            accepted[source] += 1
            stats[source]["kept"] += 1
            yield item

    return generate(), stats  # type: ignore[return-value]


def instruction_problem(item: dict[str, Any]) -> str | None:
    text = (item.get("instruction") or "").strip()
    if not text:
        return "empty_instruction"
    if TEMPLATE_MARKER.search(text):
        return "template_marker"
    if REPEATED_WORD.search(text):
        return "repeated_word"
    if item.get("action") == "click" and len(text) > MAX_CLICK_INSTRUCTION:
        return "instruction_too_long"
    return None


def valid_geometry(item: dict[str, Any]) -> bool:
    wh = item.get("image_wh")
    if not wh or len(wh) != 2 or not all(_positive(value) for value in wh):
        return False
    width, height = wh
    box = item.get("bbox_xyxy")
    point = item.get("point")
    start = item.get("drag_start")
    end = item.get("drag_end")
    geometry_count = sum((box is not None, point is not None, start is not None))
    if geometry_count != 1:
        return False
    if box is not None and not _valid_box(box, width, height):
        return False
    if point is not None and not _valid_point(point, width, height):
        return False
    if (start is None) != (end is None):
        return False
    return start is None or (_valid_point(start, width, height) and _valid_point(end, width, height))


def box_too_large(item: dict[str, Any], maximum_fraction: float = 0.05) -> bool:
    box = item.get("bbox_xyxy")
    if box is None:
        return False
    width, height = item["image_wh"]
    x0, y0, x1, y1 = box
    return ((x1 - x0) * (y1 - y0)) / (width * height) > maximum_fraction


def run_gpu_filters(
    records: Iterable[dict[str, Any]],
    omniparser_contains: Callable[[dict[str, Any]], bool],
    model_alignment_valid: Callable[[dict[str, Any]], bool],
) -> Iterator[dict[str, Any]]:
    """Later GPU stage for OmniParser containment and model misalignment checks."""
    for item in records:
        if omniparser_contains(item) and model_alignment_valid(item):
            yield item


def _valid_box(box: list[float], width: float, height: float) -> bool:
    if len(box) != 4 or not all(_number(value) for value in box):
        return False
    x0, y0, x1, y1 = box
    return 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height


def _valid_point(point: list[float], width: float, height: float) -> bool:
    return len(point) == 2 and all(_number(value) for value in point) and 0 <= point[0] <= width and 0 <= point[1] <= height


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and isfinite(value)


def _positive(value: Any) -> bool:
    return _number(value) and value > 0

