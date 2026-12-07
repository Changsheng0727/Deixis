"""Run the Deixis data job on Modal instead of HF Jobs.

Resource parameters follow the current Modal docs:
- cpu is physical cores, memory and ephemeral_disk are MiB, and the
  ephemeral_disk maximum is 3.0 TiB (3,145,728 MiB):
  https://modal.com/docs/guide/resources
- function timeout maximum is 24 hours: https://modal.com/docs/guide/timeouts
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import modal

from data.image_cap import MAX_RECORDS_PER_IMAGE

DATA_DIR = Path(__file__).resolve().parent
REMOTE_ROOT = "/workspace"

CPU_CORES = 8.0
MEMORY_MIB = 32 * 1024
# The server accepts ephemeral_disk only between 524288 and 3145728 MiB, so
# the smallest legal request is the 512 GiB default quota. The largest single
# source peaks near 30 GB (ScaleCUA, see sources.yaml) and the job deletes
# each source before the next, so 512 GiB is ample. Disk is billed through a
# 20:1 memory ratio (512 GiB -> 25.6 GiB), already covered by the 32 GiB
# memory request.
EPHEMERAL_DISK_MIB = 512 * 1024
TIMEOUT_S = 24 * 60 * 60

app = modal.App("deixis-data")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("p7zip-full")
    .pip_install_from_requirements(str(DATA_DIR / "requirements.txt"))
    .add_local_dir(
        DATA_DIR,
        remote_path=f"{REMOTE_ROOT}/data",
        ignore=lambda path: any(part in {".venv", ".cache", "__pycache__"} for part in path.parts),
    )
)


@app.function(
    image=image,
    cpu=CPU_CORES,
    memory=MEMORY_MIB,
    ephemeral_disk=EPHEMERAL_DISK_MIB,
    timeout=TIMEOUT_S,
    secrets=[modal.Secret.from_name("deixis-hf")],
)
def run_data_job(
    repo_id: str,
    only: str | None = None,
    limit: int | None = None,
    candidate_limit: int = 50_000,
    max_records_per_image: int = MAX_RECORDS_PER_IMAGE,
) -> None:
    command = [
        sys.executable,
        "-m",
        "data.hf_job",
        "--repo-id",
        repo_id,
        "--candidate-limit",
        str(candidate_limit),
        "--max-records-per-image",
        str(max_records_per_image),
    ]
    if only is not None:
        command += ["--only", only]
    if limit is not None:
        command += ["--limit", str(limit)]
    # Inherited streams reach the app logs, so `modal app logs` shows progress.
    subprocess.run(command, cwd=REMOTE_ROOT, check=True)


@app.local_entrypoint()
def main(
    repo_id: str,
    only: str | None = None,
    limit: int | None = None,
    candidate_limit: int = 50_000,
    max_records_per_image: int = MAX_RECORDS_PER_IMAGE,
) -> None:
    run_data_job.remote(
        repo_id=repo_id,
        only=only,
        limit=limit,
        candidate_limit=candidate_limit,
        max_records_per_image=max_records_per_image,
    )
