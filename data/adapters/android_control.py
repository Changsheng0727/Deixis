from __future__ import annotations

import gzip
import json
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO

from tfrecord import example_pb2

from .base import Context, record


def adapt(raw: dict[str, Any], context: Context) -> Iterator[dict[str, Any]]:
    """Adapt one decoded AndroidControl TFRecord episode.

    The official source is GCS-only (gs://gresearch/android_control). The downloader
    fetches the GZIP TFRecord shards over HTTPS and iter_records decodes them here.
    """
    screenshots = raw.get("screenshots", [])
    widths = raw.get("screenshot_widths", [])
    heights = raw.get("screenshot_heights", [])
    actions = raw.get("actions", [])
    instructions = raw.get("step_instructions", [])
    episode = str(raw.get("episode_id", "unknown"))
    for index, (action_value, instruction) in enumerate(zip(actions, instructions)):
        action = json.loads(action_value) if isinstance(action_value, str) else action_value
        action_type = action.get("action_type", "")
        if action_type not in {"click", "long_press"}:
            continue
        if index >= len(screenshots) or index >= len(widths) or index >= len(heights):
            continue
        image_path = f"episodes/{episode}/{index}.png"
        image_bytes = screenshots[index]
        wh = (int(widths[index]), int(heights[index]))
        point = [float(action["x"]), float(action["y"])]
        yield record(
            context,
            image_path=image_path,
            image_wh=wh,
            instruction=instruction,
            point=point,
            action=action_type,
            platform="android",
            raw_id=f"{episode}:{index}",
            image_bytes=image_bytes,
        )


def iter_episode_dicts(stream: BinaryIO) -> Iterator[dict[str, Any]]:
    """Decode episode dicts from a GZIP TFRecord stream (CRC fields skipped)."""
    while True:
        header = stream.read(8)
        if len(header) < 8:
            return
        (length,) = struct.unpack("<Q", header)
        stream.read(4)
        payload = stream.read(length)
        if len(payload) < length:
            return
        stream.read(4)
        yield decode_episode(example_pb2.Example.FromString(payload))


def decode_episode(example: Any) -> dict[str, Any]:
    features = example.features.feature
    return {
        "episode_id": features["episode_id"].int64_list.value[0],
        "screenshots": list(features["screenshots"].bytes_list.value),
        "screenshot_widths": list(features["screenshot_widths"].int64_list.value),
        "screenshot_heights": list(features["screenshot_heights"].int64_list.value),
        "actions": [value.decode() for value in features["actions"].bytes_list.value],
        "step_instructions": [value.decode() for value in features["step_instructions"].bytes_list.value],
    }


def iter_records(root: Path, context: Context) -> Iterator[dict[str, Any]]:
    for path in sorted(root.glob("android_control-*-of-*")):
        with path.open("rb") as handle, gzip.GzipFile(fileobj=handle) as stream:
            for raw in iter_episode_dicts(stream):
                yield from adapt(raw, context)
