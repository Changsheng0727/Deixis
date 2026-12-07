"""--sampling mix: the Trainer reads the mix_order interleave in dataset order.

Regression for the a0-v2 run: TrainingArguments defaulted to
train_sampling_strategy="random", so the Trainer shuffled the epoch and the
mix weights never reached the source shares. These tests drive sft.main with
faked hub/data access and assert the config carries "sequential" under
--sampling mix (and "random" by default), that the MIX line reports the
weighted shares over the first max_steps x batch x grad_accum examples, and
that checkpoint resume with the sequential sampler restores the data position.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

from train import sft
from train.callbacks import TimeBasedCheckpointCallback
from train.tests.test_trainer_datasets import (
    FakeTrainer,
    RecordingTransform,
    TinyProcessor,
    TinyTokenizer,
    make_records,
    patch_hub_and_models,
    tiny_model,
)

WEIGHTS = {"a": 1.0, "b": 1.0, "c": 0.25}
COUNTS = {"a": 600, "b": 600, "c": 150}  # proportional to WEIGHTS, so no queue drains inside the window


def fake_records(source, count):
    return [
        {
            "id": f"{source}-{index}",
            "source": source,
            "image_sha": f"sha-{source}-{index}",
            "image_wh": [64, 64],
            "instruction": "click",
            "bbox_xyxy": [0.0, 0.0, 10.0, 10.0],
            "point": None,
            "app": None,
        }
        for index in range(count)
    ]


def run_main(monkeypatch, tmp_path, extra_argv):
    """sft.main on three fake sources; returns (SFTConfig, trainer kwargs)."""
    records_by_source = {source: fake_records(source, COUNTS[source]) for source in WEIGHTS}
    mix_path = tmp_path / "mix.yaml"
    mix_path.write_text("".join(f"{source}: {weight}\n" for source, weight in WEIGHTS.items()))
    patch_hub_and_models(monkeypatch)
    monkeypatch.setattr(sft, "shard_files", lambda api, repo, source: ([f"{source}-records"], [f"{source}-images"]))
    monkeypatch.setattr(sft, "download_files", lambda repo, files, cache: [Path(name) for name in files])
    monkeypatch.setattr(
        sft, "iter_records", lambda paths: iter(records_by_source[paths[0].name.split("-")[0]])
    )
    monkeypatch.setattr(sft, "drop_overlength", lambda records, processor, max_length, prompt_mode: records)
    monkeypatch.setattr(sft, "fetch_latest_checkpoint", lambda repo, dest: None)
    monkeypatch.setattr(sys.modules["trl"], "SFTTrainer", FakeTrainer)

    argv = [
        "--mix",
        str(mix_path),
        "--ckpt-repo",
        "some/repo",
        "--output-dir",
        str(tmp_path / "out"),
        "--data-cache",
        str(tmp_path / "cache"),
        *extra_argv,
    ]
    assert sft.main(argv) == 0
    (trainer,) = FakeTrainer.instances
    return trainer.kwargs["args"], trainer.kwargs


def mix_line(captured_out):
    return next(line for line in captured_out.splitlines() if line.startswith("MIX "))


def mix_shares(captured_out):
    payload = mix_line(captured_out).split("first_n_share=", 1)[1]
    return {piece.split(":")[0]: float(piece.split(":")[1]) for piece in payload.split(",")}


def test_mix_sampling_applies_weights_and_sets_sequential(monkeypatch, tmp_path, capsys):
    config, kwargs = run_main(
        monkeypatch,
        tmp_path,
        ["--sampling", "mix", "--max-steps", "100", "--batch-size", "1", "--grad-accum", "8"],
    )
    assert config.train_sampling_strategy == "sequential"
    # The held-out eval path is untouched by the sampling switch.
    assert kwargs["eval_dataset"] is not None
    assert config.eval_strategy == "steps"

    out = capsys.readouterr().out
    line = mix_line(out)
    assert line.startswith("MIX sampling=mix ")
    shares = mix_shares(out)
    total = sum(WEIGHTS.values())
    for source, weight in WEIGHTS.items():
        assert shares[source] == pytest.approx(weight / total, abs=0.03), line


def test_default_sampling_stays_random(monkeypatch, tmp_path, capsys):
    config, _ = run_main(monkeypatch, tmp_path, [])
    assert config.train_sampling_strategy == "random"
    assert mix_line(capsys.readouterr().out) == "MIX sampling=random first_n_share=uniform by record count"


def test_sequential_resume_restores_data_position(tmp_path):
    """Checkpoint resume with the sequential sampler skips exactly the trained batches."""
    records, stores = make_records(tmp_path, count=8)

    def build(seen, name, max_steps):
        dataset = Dataset.from_list(records)
        dataset.set_transform(RecordingTransform(stores, seen))
        processor = TinyProcessor(TinyTokenizer())
        config = SFTConfig(
            output_dir=str(tmp_path / name),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=max_steps,
            bf16=False,
            seed=13,
            data_seed=13,
            logging_steps=100,
            save_strategy="no",
            max_length=512,
            completion_only_loss=True,
            train_sampling_strategy="sequential",
            dataloader_num_workers=0,
            remove_unused_columns=False,
            report_to=[],
            disable_tqdm=True,
        )
        return SFTTrainer(
            model=tiny_model(),
            args=config,
            train_dataset=dataset,
            processing_class=processor,
            data_collator=DataCollatorForVisionLanguageModeling(
                processor=processor, max_length=512, completion_only_loss=True
            ),
            callbacks=[TimeBasedCheckpointCallback(interval_minutes=0.0)],
        )

    seen_first: list[str] = []
    first = build(seen_first, "first", max_steps=2)
    first.train()
    assert first.state.global_step == 2
    checkpoint = tmp_path / "first" / "checkpoint-2"
    assert checkpoint.is_dir()

    seen_fresh: list[str] = []
    fresh = build(seen_fresh, "fresh", max_steps=4)
    fresh.train()
    assert fresh.state.global_step == 4

    # SFTTrainer reads one sample at init; drop it so the lists hold batches only.
    first_samples = seen_first[1:]
    fresh_samples = seen_fresh[1:]
    assert first_samples == fresh_samples[: len(first_samples)]

    seen_resumed: list[str] = []
    resumed = build(seen_resumed, "resumed", max_steps=4)
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed.state.global_step == 4
    resumed_samples = seen_resumed[1:]
    assert resumed_samples == fresh_samples[4 : 4 + len(resumed_samples)]
