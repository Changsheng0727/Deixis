from __future__ import annotations

import json
import re
from collections.abc import Iterator
from math import isfinite
from pathlib import Path
from typing import Any

from .base import Context, record, scale_point

# Verified against data/index.json and one trajectory per benchmark: OSWorld and
# OSWorld 2 drive a desktop VM with pointer tools on screenshots, AndroidWorld taps
# an emulator screen. AutomationBench (REST API calls), PinchBench (terminal and
# file tools) and Agents' Last Exam (shell and file tools, "no GUI actions") never
# touch a screen and have no step images, so they are dropped.
GUI_BENCHMARKS = {"OSWorld", "OSWorld 2", "AndroidWorld"}
POINT_CALLS = {"click_desktop", "double_click_desktop", "right_click_desktop", "click_at_desktop", "mobile_click"}
NUMBER = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")
TAG = re.compile(r"<[^>]*>?")


def parse_coordinate(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if isfinite(value) else None
    match = NUMBER.fullmatch(TAG.sub("", str(value)).strip())
    return float(match.group()) if match else None


def parse_point(args: dict[str, Any] | None) -> list[float] | None:
    args = args or {}
    x = parse_coordinate(args.get("x"))
    y = parse_coordinate(args.get("y"))
    return [x, y] if x is not None and y is not None else None


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    trajectory_id = raw.get("id")
    if not trajectory_id or raw.get("benchmark") not in GUI_BENCHMARKS:
        return
    for index, step in enumerate(raw.get("steps", [])):
        image_path = step.get("image", "")
        if not image_path:
            continue
        wh = context.dimensions(image_path)
        if not wh:
            continue
        for call_index, call in enumerate(step.get("calls", [])):
            if call.get("name") not in POINT_CALLS:
                continue
            point = parse_point(call.get("args", {}))
            if point is None:
                continue
            args = call["args"]
            instruction = args.get("element") or step.get("note") or step.get("thought")
            if not instruction:
                continue
            point = scale_point(point, wh, 1000)
            name = call["name"]
            yield record(
                context,
                image_path=image_path,
                image_wh=wh,
                instruction=instruction,
                point=point,
                action=name.removesuffix("_desktop").removeprefix("mobile_"),
                app=raw.get("benchmark"),
                platform="android" if name.startswith("mobile_") else "desktop",
                raw_id=f"{trajectory_id}:{index}:{call_index}",
            )


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    raws: list[dict[str, Any]] = []
    needed: set[str] = set()
    for path in sorted(root.glob("data/t/*.json")):
        raw = json.loads(path.read_text())
        if raw.get("benchmark") not in GUI_BENCHMARKS:
            continue
        raws.append(raw)
        for step in raw.get("steps", []):
            if step.get("image") and any(
                call.get("name") in POINT_CALLS and "x" in call.get("args", {}) and "y" in call.get("args", {})
                for call in step.get("calls", [])
            ):
                needed.add(step["image"])
    if needed and context.fetch_missing:
        context.bulk_fetch(needed)
    dropped = 0
    for raw in raws:
        for step in raw.get("steps", []):
            dropped += sum(
                1
                for call in step.get("calls", [])
                if call.get("name") in POINT_CALLS and parse_point(call.get("args", {})) is None
            )
        yield from adapt(raw, context)
    print(f"hcompany_trajectories: dropped {dropped} point calls with an unparsable coordinate")
