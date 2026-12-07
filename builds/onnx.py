# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "huggingface-hub==2.6.0",
#   "mobius-onnx @ https://github.com/onnxruntime/mobius/archive/6bbbcbdd85ffbc4b2525e273521246bcefc99901.zip",
#   "onnx==1.21.0",
#   "onnxruntime==1.32.0",
#   "torch==2.11.0",
#   "transformers==5.26.0",
# ]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


COMPONENTS = {
    "decoder": "decoder_model_merged",
    "embedding": "embed_tokens",
    "vision_encoder": "vision_encoder",
}
ASSET_SUFFIXES = {".json", ".jinja", ".model", ".txt"}

# Runs in a subprocess: this file is named onnx.py, so an in-process
# "import onnx" would resolve to this module instead of the onnx package.
SAVE_FP16_SNIPPET = (
    "import sys; from pathlib import Path; import onnx; "
    "model = onnx.load(sys.argv[1]); "
    "destination = Path(sys.argv[2]); "
    "onnx.save_model(model, str(destination), save_as_external_data=True, "
    "all_tensors_to_one_file=True, location=destination.name + '.data')"
)


def component_filename(component: str, variant: str) -> str:
    if component not in COMPONENTS:
        raise ValueError(
            f"Unknown component {component!r}; choose from {sorted(COMPONENTS)}"
        )
    return f"{COMPONENTS[component]}_{variant}.onnx"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a Qwen3.5 VLM to a Transformers.js WebGPU ONNX layout "
            "(q4f16 graphs plus fp16 companions)."
        )
    )
    parser.add_argument("model_repo")
    parser.add_argument("revision")
    parser.add_argument("output_dir", type=Path)
    return parser.parse_args()


def require_empty_output(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"Refusing to write into non-empty directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)


def run(command: list[str], cwd: Path | None = None) -> None:
    subprocess.run(command, cwd=cwd, check=True)


def export_model(model_repo: str, revision: str, raw_dir: Path) -> None:
    run(
        [
            sys.executable,
            "-m",
            "mobius",
            "build",
            "--model",
            model_repo,
            "--revision",
            revision,
            "--output",
            str(raw_dir),
            "--dtype",
            "f16",
            "--ep",
            "webgpu",
            "--external-data",
            "onnx",
            "--max-workers",
            "2",
            "--release",
        ]
    )


def quantize_component(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise SystemExit(f"Mobius did not produce expected component: {source}")
    run(
        [
            sys.executable,
            "-m",
            "onnxruntime.quantization.matmul_nbits_quantizer",
            "--input_model",
            str(source),
            "--output_model",
            str(destination),
            "--quant_method",
            "default",
            "--bits",
            "4",
            "--block_size",
            "32",
            "--symmetric",
            "--accuracy_level",
            "4",
            "--quant_format",
            "QOperator",
            "--op_types_to_quantize",
            "MatMul",
            "Gather",
        ],
        cwd=source.parent,
    )


def save_fp16_component(source: Path, destination: Path, cwd: Path) -> None:
    if not source.is_file():
        raise SystemExit(f"Mobius did not produce expected component: {source}")
    run(
        [sys.executable, "-c", SAVE_FP16_SNIPPET, str(source), str(destination)],
        cwd=cwd,
    )


def download_runtime_assets(
    model_repo: str, revision: str, output_dir: Path
) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    files = HfApi().list_repo_files(repo_id=model_repo, revision=revision)
    for filename in files:
        path = Path(filename)
        if (
            len(path.parts) == 1
            and path.suffix in ASSET_SUFFIXES
            and not filename.endswith(".index.json")
        ):
            source = hf_hub_download(
                repo_id=model_repo,
                filename=filename,
                revision=revision,
            )
            shutil.copy2(source, output_dir / path.name)


def print_sizes(output_dir: Path) -> None:
    print("ONNX artifacts:")
    for path in sorted(output_dir.rglob("*")):
        if path.is_file():
            print(f"{path.stat().st_size:,}\t{path.relative_to(output_dir)}")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    require_empty_output(output_dir)
    with tempfile.TemporaryDirectory() as work_dir:
        raw_dir = Path(work_dir) / "raw"
        export_model(args.model_repo, args.revision, raw_dir)
        onnx_dir = output_dir / "onnx"
        onnx_dir.mkdir()
        for component in COMPONENTS:
            source = raw_dir / component / "model.onnx"
            quantize_component(source, onnx_dir / component_filename(component, "q4f16"))
            save_fp16_component(
                source, onnx_dir / component_filename(component, "fp16"), Path(work_dir)
            )
        download_runtime_assets(args.model_repo, args.revision, output_dir)
    print_sizes(output_dir)


if __name__ == "__main__":
    main()
