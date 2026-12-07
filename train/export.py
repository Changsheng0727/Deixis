"""Merge a LoRA checkpoint into a bf16 model and push it under a tag.

The tag is a git tag on the private repo's main branch, so the harness loads
the export with HARNESS_MODEL=<repo> HARNESS_REVISION=<tag> on vLLM.

With --alpha < 1 the LoRA delta is scaled before the merge (WiSE-FT), so the
export is base + alpha * (finetuned - base).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from .hub import CHECKPOINT_BRANCH, fetch_latest_checkpoint, push_export


def _alpha(value: str) -> float:
    alpha = float(value)
    if not 0.0 < alpha <= 1.0:
        raise argparse.ArgumentTypeError(f"alpha must be in (0, 1], got {alpha}")
    return alpha


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-repo", required=True, help="private HF model repo with checkpoints")
    parser.add_argument("--checkpoint", default=None, help="e.g. checkpoints/checkpoint-200; default: latest")
    parser.add_argument("--tag", required=True, help="export tag, e.g. stage-a-lora-r16-step200")
    parser.add_argument("--revision", default=None, help="base model revision override")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/export"))
    parser.add_argument(
        "--alpha",
        type=_alpha,
        default=1.0,
        help="WiSE-FT scale of the LoRA delta in (0, 1]; merged = base + alpha * (finetuned - base)",
    )
    return parser.parse_args(argv)


def scale_lora_deltas(peft_model, alpha: float) -> int:
    """Multiply every LoRA adapter scaling by alpha, so merge_and_unload adds alpha * delta."""
    from peft.tuners.lora import LoraLayer

    scaled = 0
    for module in peft_model.modules():
        if isinstance(module, LoraLayer):
            for adapter in module.scaling:
                module.scaling[adapter] *= alpha
            scaled += 1
    if scaled == 0:
        raise SystemExit("no LoRA layers found to scale")
    return scaled


def main(argv=None) -> int:
    args = parse_args(argv)

    import torch
    from huggingface_hub import HfApi, snapshot_download
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    work_dir: Path = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.checkpoint is None:
        checkpoint = fetch_latest_checkpoint(args.ckpt_repo, work_dir / "resume")
        if checkpoint is None:
            raise SystemExit(f"no checkpoint found in {args.ckpt_repo}")
    else:
        local = snapshot_download(
            args.ckpt_repo,
            revision=CHECKPOINT_BRANCH,
            allow_patterns=[f"{args.checkpoint}/**"],
            cache_dir=str(work_dir / ".cache"),
        )
        checkpoint = Path(local) / args.checkpoint
    print(f"EXPORT merging {checkpoint}", flush=True)

    peft_config = PeftConfig.from_pretrained(str(checkpoint))
    base_model = peft_config.base_model_name_or_path
    if not base_model:
        raise SystemExit("the adapter does not name its base model")
    revision = args.revision or peft_config.revision

    model = AutoModelForMultimodalLM.from_pretrained(
        base_model, revision=revision, dtype=torch.bfloat16, token=True, trust_remote_code=False
    )
    model = PeftModel.from_pretrained(model, str(checkpoint), token=True)
    if args.alpha != 1.0:
        scaled = scale_lora_deltas(model, args.alpha)
        print(f"EXPORT wise-ft alpha={args.alpha} scaled {scaled} LoRA layers", flush=True)
    merged = model.merge_and_unload()

    merged_dir = work_dir / "merged"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    processor = AutoProcessor.from_pretrained(
        base_model, revision=revision, token=True, trust_remote_code=False
    )
    processor.save_pretrained(merged_dir)

    push_export(HfApi(), args.ckpt_repo, merged_dir, args.tag)
    print(f"EXPORTED {args.ckpt_repo} tag={args.tag}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
