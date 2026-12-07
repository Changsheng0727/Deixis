"""GRPO rope-index crash on mixed-length generation batches (plan Q4, lane/grpofix).

TRL's GRPO trainer left-pads prompt_ids for generation but builds
mm_token_type_ids with a second processor call that follows the tokenizer's
padding side (right for Holo): trl/trainer/grpo_trainer.py:2600 pads left,
:2695 pads right. In a generation batch whose prompts differ in length, a
shorter prompt's rows carry left pads while its right-padded mm row starts
with the image run, so the attention mask selects a window that cuts the run
and Qwen3_5's get_rope_index (transformers modeling_qwen3_5.py:1528) crashes
with "shape mismatch: value tensor ... cannot be broadcast", or silently
drops the image when the run falls fully outside the window. The fix
(train/grpo.py align_processor_padding) left-pads the trainer's processor so
both sides share one layout.

These tests build the exact tensor assembly TRL produces, with the real
Holo-3.1-0.8B processor files (no weights) and synthetic screenshots, and
check the 3D rope positions against an unpadded single-prompt reference.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoProcessor
from trl.data_utils import prepare_multimodal_messages

from train import grpo
from train.format import CHAT_TEMPLATE_KWARGS, build_messages

CACHE = Path(__file__).resolve().parents[1] / ".cache" / "holo-processor"
# Synthetic screenshots at the sizes our data mixes (and the tall phone one).
SIZES = [(1920, 1080), (3840, 2160), (2560, 1440), (1080, 2400)]
COMPLETION_LEN = 16


@pytest.fixture(scope="module")
def snapshot():
    return snapshot_download(
        grpo.DEFAULT_MODEL,
        revision=grpo.DEFAULT_REVISION,
        allow_patterns=["*.json", "*.jinja", "*.txt"],  # processor files only, no weights
        cache_dir=CACHE,
    )


@pytest.fixture(scope="module")
def processor(snapshot):
    return AutoProcessor.from_pretrained(snapshot)


@pytest.fixture(scope="module")
def rope_model(snapshot):
    """get_rope_index reads only self.config, so no weights are loaded."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    model = Qwen3_5Model.__new__(Qwen3_5Model)
    model.config = Qwen3_5Config.from_pretrained(snapshot)
    return model


def make_prompt(size):
    image = Image.new("RGB", size, (128, 64, 32))
    messages = build_messages("Click the close button")
    return prepare_multimodal_messages(messages, images=[image]), image


def trl_assembly(processor, prompts, images):
    """The tensors TRL's _generate_and_score_completions feeds the loss.

    Mirrors grpo_trainer.py: call A (:1853) renders and tokenizes the prompts,
    prompt ids are left-padded (:2600), call B (:2695) re-renders them for the
    loss and returns mm_token_type_ids with the tokenizer's padding side, and
    the mm rows are extended with completion zeros (:2748).
    """
    tokenized = processor.apply_chat_template(
        conversation=prompts,
        tools=None,
        chat_template=None,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        **CHAT_TEMPLATE_KWARGS,
    )
    texts = [
        processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS)
        for prompt in prompts
    ]
    loss_inputs = processor(images=images, text=texts, padding=True, return_tensors="pt")

    width = max(len(ids) for ids in tokenized["input_ids"])
    prompt_ids = torch.stack(
        [torch.cat([torch.zeros(width - len(ids), dtype=torch.long), torch.tensor(ids)]) for ids in tokenized["input_ids"]]
    )
    prompt_mask = torch.stack(
        [
            torch.cat([torch.zeros(width - len(ids), dtype=torch.long), torch.ones(len(ids), dtype=torch.long)])
            for ids in tokenized["input_ids"]
        ]
    )
    completion_ids = torch.ones((len(prompts), COMPLETION_LEN), dtype=torch.long)
    completion_mask = torch.ones_like(completion_ids)
    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
    attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
    mm_token_type_ids = torch.cat(
        [loss_inputs["mm_token_type_ids"], torch.zeros(completion_ids.shape, dtype=torch.long)], dim=1
    )
    return input_ids, attention_mask, mm_token_type_ids, loss_inputs["image_grid_thw"]


def rope(model, input_ids, attention_mask, mm_token_type_ids, image_grid_thw):
    return model.get_rope_index(
        input_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask,
    )


def test_right_padded_mm_crashes_get_rope_index(processor, rope_model):
    """The reproduction: a short prompt's group cut from a wider generation batch.

    Pair from the failing run: the 2560x1440 prompt pads the batch to 3779+16,
    so the 1920x1080 rows carry 1560 left pads and the mask window cuts their
    image run (2040 tokens at mm offset 4) down to its last 484.
    """
    # The shared module-scoped processor: set the padding side this test needs.
    processor.tokenizer.padding_side = "right"  # the Hub default the bug needs
    sizes = [(1920, 1080), (2560, 1440)]
    prompts, images = zip(*(make_prompt(size) for size in sizes for _ in range(2)))
    input_ids, attention_mask, mm_token_type_ids, grid = trl_assembly(processor, list(prompts), list(images))
    # Micro-batch of the first prompt's group, as TRL chunks the generation batch.
    with pytest.raises(RuntimeError, match="cannot be broadcast"):
        rope(rope_model, input_ids[0:2], attention_mask[0:2], mm_token_type_ids[0:2], grid[0:2])


def test_left_padded_processor_repairs_mixed_size_batches(processor, rope_model):
    """With the fix, every group of a mixed-size batch gets the reference positions."""
    grpo.align_processor_padding(processor)
    assert processor.tokenizer.padding_side == "left"
    prompts, images = zip(*(make_prompt(size) for size in SIZES for _ in range(2)))
    input_ids, attention_mask, mm_token_type_ids, grid = trl_assembly(processor, list(prompts), list(images))
    for group, size in enumerate(SIZES):
        rows = slice(2 * group, 2 * group + 2)
        positions, deltas = rope(
            rope_model, input_ids[rows], attention_mask[rows], mm_token_type_ids[rows], grid[rows]
        )
        # Reference: the same group alone, unpadded, so no window can cut the image run.
        group_prompts = [prompts[rows][0], prompts[rows][0]]
        group_images = [images[rows][0], images[rows][0]]
        ref_ids, ref_mask, ref_mm, ref_grid = trl_assembly(processor, group_prompts, group_images)
        ref_positions, ref_deltas = rope(rope_model, ref_ids, ref_mask, ref_mm, ref_grid)
        real = int(attention_mask[rows][0].sum())
        assert real == int(ref_mask[0].sum())
        assert torch.equal(positions[:, :, -real:], ref_positions)
        assert torch.equal(deltas, ref_deltas), f"group {group} ({size}) rope deltas differ"


def test_main_left_pads_the_trainer_processor(monkeypatch, tmp_path):
    """main() must configure the processor it hands to the trainer."""
    processor = SimpleNamespace(tokenizer=SimpleNamespace(padding_side="right"))
    model = SimpleNamespace(
        model=SimpleNamespace(visual=SimpleNamespace(parameters=lambda: iter(()))),
        config=SimpleNamespace(use_cache=True, text_config=SimpleNamespace(use_cache=True)),
    )
    captured = {}

    class FakeTrainer:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)
            self.state = SimpleNamespace(global_step=0)

        def train(self, resume_from_checkpoint=None):
            pass

    live_transformers = sys.modules["transformers"]
    monkeypatch.setattr(grpo, "DynamicSamplingGRPOTrainer", FakeTrainer)
    monkeypatch.setattr(grpo, "build_datasets", lambda args, api, processor: object())
    monkeypatch.setattr(grpo, "save_final_checkpoint", lambda trainer: None)
    monkeypatch.setattr(sys.modules["huggingface_hub"], "HfApi", lambda: object())
    monkeypatch.setattr(
        live_transformers, "AutoModelForMultimodalLM", SimpleNamespace(from_pretrained=lambda *a, **kw: model)
    )
    monkeypatch.setattr(
        live_transformers, "AutoProcessor", SimpleNamespace(from_pretrained=lambda *a, **kw: processor)
    )
    monkeypatch.setattr(
        sys.modules["transformers.training_args"], "is_torch_bf16_gpu_available", lambda: True
    )
    monkeypatch.setattr(grpo, "fetch_latest_checkpoint", lambda repo, dest: None)

    assert grpo.main(["--mix", "unused.yaml", "--ckpt-repo", "some/repo", "--output-dir", str(tmp_path)]) == 0
    assert captured["processing_class"] is processor
    assert processor.tokenizer.padding_side == "left"
