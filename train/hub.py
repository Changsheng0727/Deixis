"""Checkpoint and export transport for the private HF model repo.

Repo layout:
- branch "checkpoints": checkpoints/checkpoint-<step>/ plus a latest.json pointer
- branch "main": the merged bf16 export at the root, tagged per export

A preempted run resumes from the latest pointer; vLLM loads the repo at an
export tag (HARNESS_MODEL=<repo>, HARNESS_REVISION=<tag>).
"""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.errors import EntryNotFoundError, RevisionNotFoundError

CHECKPOINT_BRANCH = "checkpoints"
LATEST_JSON = "latest.json"
MAIN_BRANCH = "main"


def ensure_checkpoint_branch(api: HfApi, repo_id: str) -> None:
    try:
        api.repo_info(repo_id, revision=CHECKPOINT_BRANCH)
    except RevisionNotFoundError:
        api.create_branch(repo_id, branch=CHECKPOINT_BRANCH)


def push_checkpoint(api: HfApi, repo_id: str, checkpoint_dir: Path, step: int) -> None:
    ensure_checkpoint_branch(api, repo_id)
    relative = f"checkpoints/checkpoint-{step}"
    api.upload_folder(
        folder_path=str(checkpoint_dir),
        path_in_repo=relative,
        repo_id=repo_id,
        revision=CHECKPOINT_BRANCH,
        commit_message=f"add checkpoint {step}",
    )
    payload = json.dumps({"checkpoint": relative, "step": step}).encode("utf-8")
    api.upload_file(
        path_or_fileobj=payload,
        path_in_repo=LATEST_JSON,
        repo_id=repo_id,
        revision=CHECKPOINT_BRANCH,
        commit_message=f"point latest at checkpoint {step}",
    )


def fetch_latest_checkpoint(repo_id: str, dest_dir: Path) -> Path | None:
    """Download the checkpoint named by latest.json, or None for a fresh run."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    cache = dest_dir / ".cache"
    try:
        pointer = hf_hub_download(
            repo_id, filename=LATEST_JSON, revision=CHECKPOINT_BRANCH, cache_dir=str(cache)
        )
    except (EntryNotFoundError, RevisionNotFoundError):
        return None
    info = json.loads(Path(pointer).read_text(encoding="utf-8"))
    relative = info["checkpoint"]
    local = snapshot_download(
        repo_id,
        revision=CHECKPOINT_BRANCH,
        allow_patterns=[f"{relative}/**"],
        cache_dir=str(cache),
    )
    checkpoint = Path(local) / relative
    return checkpoint if checkpoint.is_dir() else None


def push_export(api: HfApi, repo_id: str, merged_dir: Path, tag: str) -> None:
    api.upload_folder(
        folder_path=str(merged_dir),
        repo_id=repo_id,
        revision=MAIN_BRANCH,
        commit_message=f"export {tag}",
    )
    api.create_tag(repo_id, tag=tag, revision=MAIN_BRANCH, repo_type="model")
