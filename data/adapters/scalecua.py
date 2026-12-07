from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import IMAGE_SUFFIXES, Context, iter_jsonl, record, scale_box, scale_point

ACTION = re.compile(r"(?:click|left_click|right_click)\s*\(\s*x\s*=\s*([0-9.]+)\s*,\s*y\s*=\s*([0-9.]+)")
BOX = re.compile(r"<box>\s*\[\[?\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]\]?\s*</box>")
REF = re.compile(r"<ref>(.*?)</ref>", re.DOTALL)


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    image_path = raw.get("image")
    messages = raw.get("conversations", [])
    if not image_path or len(messages) < 2:
        return
    wh = context.dimensions(image_path, (int(raw["width"]), int(raw["height"])))
    if not wh:
        return
    platform = None
    if context.raw_path:
        # annotations/data_20250421_Android_action_grounding_*.jsonl -> android
        parts = context.raw_path.name.split("_")
        if len(parts) > 2:
            platform = parts[2].lower()
    prompt = messages[0].get("value", "").replace("<image>", "").strip()
    answer = messages[-1].get("value", "")
    action = ACTION.search(answer)
    if action:
        coordinate = [float(action.group(1)), float(action.group(2))]
        point = scale_point(coordinate, wh, 1.0) if max(coordinate) <= 1 else coordinate
        yield record(
            context,
            image_path=image_path,
            image_wh=wh,
            instruction=prompt,
            point=point,
            action="click",
            platform=platform,
        )
        return
    box = BOX.search(answer)
    if not box:
        return
    # internvl_grounding lines ask for the bbox of a <ref> description
    ref = REF.search(prompt)
    instruction = ref.group(1).strip() if ref else prompt
    bbox = [float(box.group(index)) for index in range(1, 5)]
    bbox = scale_box(bbox, wh, 1.0) if max(bbox) <= 1 else bbox
    yield record(
        context,
        image_path=image_path,
        image_wh=wh,
        instruction=instruction,
        bbox=bbox,
        action="click",
        platform=platform,
    )


def image_index(root: Path) -> dict[str, list[str]]:
    """Basename -> extracted paths relative to root, for every image in the group."""
    index: dict[str, list[str]] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            index.setdefault(path.name, []).append(path.relative_to(root).as_posix())
    return index


def resolve_image(index: dict[str, list[str]], image: str) -> str | None:
    """Map an annotation image path to the extracted file whose path ends with it.

    Tar members add a platform prefix the annotations do not carry, and the prefix
    varies by platform and date (ubuntu/files/..., windows/images/...,
    iphone/white/images/...), so the annotation path is matched as a suffix.
    """
    image = image.removeprefix("./")
    candidates = index.get(image.rsplit("/", 1)[-1], [])
    suffix = f"/{image}"
    matches = [relative for relative in candidates if relative == image or relative.endswith(suffix)]
    if len(matches) == 1:
        return matches[0]
    if not matches and len(candidates) == 1:
        return candidates[0]
    return None


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    index = image_index(root)
    dropped = 0
    for path in sorted(root.glob("annotations/*grounding*.jsonl")):
        child = Context(**{**context.__dict__, "raw_path": path})
        for raw in iter_jsonl(path):
            resolved = resolve_image(index, raw["image"]) if raw.get("image") else None
            if resolved is None:
                dropped += 1
                continue
            yield from adapt({**raw, "image": resolved}, child)
    if dropped:
        print(f"scalecua: dropped {dropped} records whose image is not in the extracted archives")
