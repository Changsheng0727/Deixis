from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ijson
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import RemoteEntryNotFoundError
from PIL import Image

from ..downloader import download_paths

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass
class Context:
    source: str
    repo_id: str | None
    revision: str | None
    root: Path | None = None
    raw_path: Path | None = None
    image_wh: tuple[int, int] | None = None
    row_index: int | None = None
    image_index: dict[str, Path] = field(default_factory=dict)
    image_index_ready: list[bool] = field(default_factory=lambda: [False])
    fetch_missing: bool = False
    image_repo_id: str | None = None
    image_revision: str | None = None
    remote_image_index: dict[str, str] = field(default_factory=dict)
    remote_index_ready: list[bool] = field(default_factory=lambda: [False])
    resolved_images: dict[str, str] = field(default_factory=dict)

    def image_ref(self, path: str) -> str:
        path = path.removeprefix("./")
        repo_id = self.image_repo_id or self.repo_id
        revision = self.image_revision or self.revision
        path = self.resolved_images.get(path, path)
        if repo_id and revision:
            return f"hf://datasets/{repo_id}@{revision}/{path}"
        return f"source://{self.source}/{path}"

    def remote_index(self) -> dict[str, str]:
        if not self.remote_index_ready[0]:
            repo_id = self.image_repo_id or self.repo_id
            revision = self.image_revision or self.revision
            for filename in HfApi().list_repo_files(repo_id, repo_type="dataset", revision=revision):
                if Path(filename).suffix.lower() in IMAGE_SUFFIXES:
                    self.remote_image_index.setdefault(Path(filename).name, filename)
            self.remote_index_ready[0] = True
        return self.remote_image_index

    def bulk_fetch(self, repo_paths: Iterable[str]) -> None:
        if not self.root:
            return
        download_paths(
            self.image_repo_id or self.repo_id,
            self.image_revision or self.revision,
            repo_paths,
            self.root,
        )

    def local_image(self, path: str) -> Path | None:
        if not self.root:
            return None
        clean = path.removeprefix("./")
        candidates = [self.root / clean]
        if self.raw_path:
            candidates.append(self.raw_path.parent / clean)
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        if self.fetch_missing and self.repo_id and self.revision:
            repo_id = self.image_repo_id or self.repo_id
            revision = self.image_revision or self.revision
            remote_path = clean
            if self.image_repo_id:
                remote_path = self.remote_index().get(Path(clean).name, clean)
            try:
                local = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        repo_type="dataset",
                        revision=revision,
                        filename=remote_path,
                        local_dir=self.root,
                    )
                )
                self.resolved_images[clean] = remote_path
                return local
            except RemoteEntryNotFoundError:
                pass
        if not self.image_index_ready[0]:
            for candidate in self.root.rglob("*"):
                if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES:
                    relative = candidate.relative_to(self.root).as_posix()
                    self.image_index.setdefault(relative, candidate)
                    self.image_index.setdefault(candidate.name, candidate)
            self.image_index_ready[0] = True
        return self.image_index.get(clean) or self.image_index.get(Path(clean).name)

    def dimensions(
        self,
        image_path: str,
        explicit: tuple[int, int] | None = None,
        image_bytes: bytes | None = None,
    ) -> tuple[int, int] | None:
        if explicit:
            return int(explicit[0]), int(explicit[1])
        if self.image_wh:
            return self.image_wh
        try:
            if image_bytes:
                with Image.open(io.BytesIO(image_bytes)) as image:
                    return image.size
            local = self.local_image(image_path)
            if local:
                with Image.open(local) as image:
                    return image.size
        except (OSError, ValueError):
            return None
        return None


def iter_json_array(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("rb") as handle:
        yield from ijson.items(handle, "item")


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def record(
    context: Context,
    *,
    image_path: str,
    image_wh: tuple[int, int] | None,
    instruction: str,
    action: str,
    bbox: list[float] | None = None,
    point: list[float] | None = None,
    drag_start: list[float] | None = None,
    drag_end: list[float] | None = None,
    app: str | None = None,
    platform: str | None = None,
    lang: str = "en",
    raw_id: str | None = None,
    image_bytes: bytes | None = None,
) -> dict[str, Any]:
    local = context.local_image(image_path)
    image_ref = context.image_ref(image_path)
    geometry = bbox or point or ((drag_start or []) + (drag_end or []))
    identity = raw_id or json.dumps(
        [context.source, image_ref, instruction, geometry], ensure_ascii=False
    )
    result: dict[str, Any] = {
        "id": hashlib.sha256(identity.encode()).hexdigest(),
        "source": context.source,
        "image_ref": image_ref,
        "image_wh": list(image_wh) if image_wh else None,
        "instruction": instruction.strip(),
        "bbox_xyxy": bbox,
        "point": point,
        "drag_start": drag_start,
        "drag_end": drag_end,
        "action": action.lower(),
        "app": app,
        "platform": platform,
        "lang": lang,
    }
    if local:
        result["_image_path"] = str(local)
    if image_bytes:
        result["_image_bytes"] = image_bytes
    return result


def center(box: Iterable[float]) -> list[float]:
    x0, y0, x1, y1 = [float(value) for value in box]
    return [(x0 + x1) / 2, (y0 + y1) / 2]


def image_payload(image: Any) -> tuple[bytes | None, tuple[int, int] | None]:
    """Bytes and size from an embedded image column (parquet bytes or viewer metadata)."""
    if not isinstance(image, dict):
        return None, None
    wh = None
    if image.get("width") and image.get("height"):
        wh = (int(image["width"]), int(image["height"]))
    return image.get("bytes"), wh


def scale_box(box: Iterable[float], wh: tuple[int, int], divisor: float) -> list[float]:
    width, height = wh
    x0, y0, x1, y1 = [float(value) for value in box]
    return [x0 * width / divisor, y0 * height / divisor, x1 * width / divisor, y1 * height / divisor]


def scale_point(point: Iterable[float], wh: tuple[int, int], divisor: float) -> list[float]:
    width, height = wh
    x, y = [float(value) for value in point]
    return [x * width / divisor, y * height / divisor]

