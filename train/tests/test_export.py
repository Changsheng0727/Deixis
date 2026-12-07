"""WiSE-FT scaled merge in train/export.py: merged(alpha) == base + alpha * (merged(1.0) - base)."""

from __future__ import annotations

import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model

from train.export import parse_args, scale_lora_deltas
from train.tests.test_trainer_datasets import tiny_model

# bf16 machine eps is 2**-8; allow a few ulps from the fp32 delta cast and the bf16 add.
RTOL, ATOL = 1.6e-2, 1e-3


def make_peft_model(seed: int = 0):
    torch.manual_seed(seed)
    model = tiny_model().to(torch.bfloat16)
    config = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )
    peft_model = get_peft_model(model, config)
    # lora_B starts at zero, which would make every delta zero; randomize it.
    for name, param in peft_model.named_parameters():
        if "lora_" in name:
            param.data.copy_(torch.randn(param.shape, dtype=torch.float32).mul_(0.05).to(param.dtype))
    return peft_model


def test_scaled_merge_matches_wise_ft():
    peft_model = make_peft_model()
    raw_base = peft_model.base_model.model.state_dict()
    # targeted layers sit under LoraLayer as <name>.base_layer.weight before the merge
    base = {
        k: v.detach().clone().float()
        for k, v in raw_base.items()
        if "lora_" not in k
    }

    merged_full = copy.deepcopy(peft_model).merge_and_unload().state_dict()

    scaled = copy.deepcopy(peft_model)
    scale_lora_deltas(scaled, 0.5)
    merged_half = scaled.merge_and_unload().state_dict()

    assert set(merged_half) == set(merged_full)
    changed = 0
    for key, full in merged_full.items():
        base_key = key.replace(".weight", ".base_layer.weight")
        base_value = base[base_key] if base_key in base else base[key]
        expected = base_value + 0.5 * (full.float() - base_value)
        torch.testing.assert_close(merged_half[key].float(), expected, rtol=RTOL, atol=ATOL)
        if not torch.equal(full, base_value.to(full.dtype)):
            changed += 1
    assert changed > 0, "the adapter did not change any weight; the test proves nothing"


def test_alpha_one_keeps_the_merge_byte_for_byte():
    peft_model = make_peft_model()
    merged_full = copy.deepcopy(peft_model).merge_and_unload().state_dict()

    scaled = copy.deepcopy(peft_model)
    scale_lora_deltas(scaled, 1.0)
    merged_one = scaled.merge_and_unload().state_dict()

    assert set(merged_one) == set(merged_full)
    for key, full in merged_full.items():
        assert torch.equal(full, merged_one[key]), key


def test_alpha_arg_defaults_and_validates():
    args = parse_args(["--ckpt-repo", "r", "--tag", "t"])
    assert args.alpha == 1.0
    assert parse_args(["--ckpt-repo", "r", "--tag", "t", "--alpha", "0.5"]).alpha == 0.5
    for bad in ("0", "-0.5", "1.0001", "2"):
        with pytest.raises(SystemExit):
            parse_args(["--ckpt-repo", "r", "--tag", "t", "--alpha", bad])
