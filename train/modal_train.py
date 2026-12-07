"""Run stage A SFT on Modal (A100-80GB or H100, secret deixis-hf).

GPU selection: DEIXIS_GPU env var (default A100-80GB, set H100 for H100).
Run from the repository root, e.g.:
  modal run train/modal_train.py --sft-args "--mix train/mix.example.yaml --max-steps 200 --ckpt-repo <repo>"
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal

TRAIN_DIR = Path(__file__).resolve().parent
ROOT = TRAIN_DIR.parent
REMOTE_ROOT = "/workspace"
GPU = os.environ.get("DEIXIS_GPU", "A100-80GB")
TIMEOUT_S = 24 * 60 * 60  # Modal maximum, https://modal.com/docs/guide/timeouts

app = modal.App("deixis-train")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "torchvision")  # PyPI wheels ship the CUDA build
    .pip_install_from_requirements(str(TRAIN_DIR / "requirements.txt"))
    .add_local_dir(
        TRAIN_DIR,
        remote_path=f"{REMOTE_ROOT}/train",
        ignore=lambda path: any(part in {".venv", ".cache", "__pycache__"} for part in path.parts),
    )
    .add_local_dir(ROOT / "harness", remote_path=f"{REMOTE_ROOT}/harness")
)


@app.function(
    image=image,
    gpu=GPU,
    cpu=8.0,
    memory=64 * 1024,
    timeout=TIMEOUT_S,
    secrets=[modal.Secret.from_name("deixis-hf")],
)
def run_train(sft_args: str) -> None:
    command = [sys.executable, "-u", "-m", "train.sft", *shlex.split(sft_args)]
    # Inherited streams reach the app logs, so `modal app logs` shows progress.
    subprocess.run(command, cwd=REMOTE_ROOT, check=True)


@app.local_entrypoint()
def main(
    sft_args: str = "--mix train/mix.example.yaml --max-steps 200 --ckpt-repo eschatialabs/deixis-ckpt-smoke",
) -> None:
    run_train.remote(sft_args=sft_args)
