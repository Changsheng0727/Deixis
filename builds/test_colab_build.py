import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "tools" / "colab-build.sh"


def dry_run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(SCRIPT), "--dry-run", *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )


def test_gguf_dry_run_builds_and_syncs_on_cpu() -> None:
    result = dry_run("gguf", "sess-1")

    assert result.returncode == 0
    out = result.stdout
    assert "DRY RUN gguf" in out
    assert "session: sess-1 (Colab CPU high-mem)" in out
    assert 'bash builds/gguf.sh "Hcompany/Holo-3.1-0.8B" "72da4c53b351eb60e10a7022279019633c479292"' in out
    assert 'hf buckets sync /content/out/gguf "hf://buckets/eschatialabs/jobs-artifacts/' in out


def test_onnx_dry_run_uses_uv_and_syncs_on_cpu() -> None:
    result = dry_run("onnx")

    assert result.returncode == 0
    out = result.stdout
    assert "session: deixis-onnx (Colab CPU high-mem)" in out
    assert 'uv run builds/onnx.py "Hcompany/Holo-3.1-0.8B"' in out
    assert "hf buckets sync /content/out/onnx" in out


def test_parity_gguf_dry_run_uses_l4_and_the_pinned_llama_cpp() -> None:
    result = dry_run("parity-gguf")

    assert result.returncode == 0
    out = result.stdout
    assert "session: deixis-parity-gguf (Colab L4 GPU)" in out
    assert 'git -C /content/llama.cpp checkout --detach "8b8de44c287ae2390adbb7a6d7e251f514602c43"' in out
    assert "--target llama-server" in out
    assert "builds/parity_llamacpp.py" in out
    assert "Holo-3.1-0.8B-Q8_0.gguf" in out
    assert "builds/parity.py" in out  # local follow-up comparison


def test_parity_onnx_dry_run_pins_the_runtime_and_compares() -> None:
    result = dry_run("parity-onnx")

    assert result.returncode == 0
    out = result.stdout
    assert "session: deixis-parity-onnx (Colab CPU high-mem)" in out
    assert "onnxruntime==1.32.0" in out
    assert "transformers==5.26.0" in out
    assert 'builds/parity_onnx.py --model-repo "Hcompany/Holo-3.1-0.8B"' in out
    assert "--max-pixels 2073600" in out
    assert "builds/parity_items.py harness/subsets/sspro_400.json runs/full/out.jsonl" in out


def test_parity_onnx_matrix_dry_run_runs_the_variants_and_summarizes() -> None:
    result = dry_run("parity-onnx-matrix")

    assert result.returncode == 0
    out = result.stdout
    assert "session: deixis-parity-onnx-matrix (Colab CPU high-mem)" in out
    # The matrix needs the fp16 graphs, so the onnx rebuild must run first.
    assert "run tools/colab-build.sh onnx first" in out
    assert "builds/parity_bf16.py" in out
    assert "--out /content/out/all-q4f16.jsonl" in out
    assert "--variant vision_encoder=fp16 --variant embedding=fp16" in out
    assert "--variant decoder=fp16 --variant embedding=fp16 --variant vision_encoder=fp16" in out
    assert out.count("--max-pixels 2073600") >= 4
    assert "builds/parity_summary.py" in out
    assert "summary.json" in out
    assert 'hf buckets sync /content/out "hf://buckets/eschatialabs/jobs-artifacts/' in out


def test_unknown_subcommand_fails_with_usage() -> None:
    result = dry_run("mlx")

    assert result.returncode == 2
    assert "Usage:" in result.stdout
