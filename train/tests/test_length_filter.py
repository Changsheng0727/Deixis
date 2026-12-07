"""Over-length sample filter and the throughput log line.

The fake processor's grid math gives known token counts: one token per
whitespace-separated word on the text side, (h//16)*(w//16) patches on the
image side, folded 2x2 into placeholder tokens like the real Qwen2VL math.
"""

from __future__ import annotations

from types import SimpleNamespace

from train.callbacks import ThroughputCallback
from train.data import drop_overlength
from train.format import image_token_count, rendered_length


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return {"input_ids": text.split()}


class FakeImageProcessor:
    merge_size = 2

    def get_number_of_image_patches(self, height, width):
        return (height // 16) * (width // 16)


class FakeProcessor:
    def __init__(self):
        self.image_processor = FakeImageProcessor()
        self.tokenizer = FakeTokenizer()

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        assert tokenize is False
        parts = []
        for message in messages:
            content = message["content"]
            if isinstance(content, str):
                parts.append(content)
                continue
            for block in content:
                parts.append("<|image_pad|>" if block["type"] == "image" else block["text"])
        return " ".join(parts)


def record(rid, wh, with_target=True):
    return {
        "id": rid,
        "source": "src",
        "image_wh": list(wh),
        "instruction": "click the button",
        "bbox_xyxy": [0.0, 0.0, 10.0, 10.0] if with_target else None,
        "point": None,
    }


def test_image_token_count_uses_grid_math_and_merge():
    # 64x64 -> 4x4 = 16 patches -> 4 tokens after the 2x2 merge.
    assert image_token_count(FakeImageProcessor(), 64, 64) == 4
    # 1024x512 -> 64x32 = 2048 patches -> 512 tokens.
    assert image_token_count(FakeImageProcessor(), 1024, 512) == 512


def test_rendered_length_swaps_placeholder_for_grid_tokens():
    from train.format import build_answer, build_messages

    processor = FakeProcessor()
    row = record("r1", (1024, 512))
    messages = build_messages(row["instruction"]) + [{"role": "assistant", "content": build_answer(row)}]
    text_tokens = len(processor.apply_chat_template(messages, tokenize=False).split())
    # The single placeholder token stands for 512 grid tokens in the collator.
    assert rendered_length(processor, row) == text_tokens - 1 + 512


def test_rendered_length_uses_the_record_task_prompt():
    from train.format import build_answer, build_messages

    processor = FakeProcessor()
    row = record("r1", (64, 64))
    row["action"] = "box"
    messages = build_messages(row["instruction"], task="box") + [
        {"role": "assistant", "content": build_answer(row)}
    ]
    text_tokens = len(processor.apply_chat_template(messages, tokenize=False).split())
    # 64x64 -> 16 patches -> 4 grid tokens after the 2x2 merge.
    assert rendered_length(processor, row) == text_tokens - 1 + 4


def test_drop_overlength_drops_and_logs_per_source(capsys):
    processor = FakeProcessor()
    small = record("small", (64, 64))
    large = record("large", (2048, 2048))  # 128x128 = 16384 patches -> 4096 tokens
    targetless = record("drag", (2048, 2048), with_target=False)
    kept = drop_overlength({"src": [small, large, targetless]}, processor, max_length=1000)
    # The targetless record passes through (split_records drops it later).
    assert [row["id"] for row in kept["src"]] == ["small", "drag"]
    out = capsys.readouterr().out
    assert "DATA src: dropped 1/3 over-length samples (33.3%) over max_length=1000" in out


def test_drop_overlength_empty_source(capsys):
    kept = drop_overlength({"src": []}, FakeProcessor(), max_length=1000)
    assert kept == {"src": []}
    assert "dropped 0/0" in capsys.readouterr().out


def test_drop_overlength_measures_negatives_with_the_run_prompt_mode(capsys):
    processor = FakeProcessor()
    small = {**record("neg", (64, 64), with_target=False), "negative_kind": "erased"}
    large = {**record("neg", (2048, 2048), with_target=False), "negative_kind": "swapped"}
    # A negative is never targetless: it is measured, and the refusal prompt is the longer one.
    assert rendered_length(processor, small, "refusal") > rendered_length(processor, small)
    kept = drop_overlength({"negatives": [small, large]}, processor, max_length=1000, prompt_mode="refusal")
    assert [row["id"] for row in kept["negatives"]] == ["neg"]
    assert "DATA negatives: dropped 1/2 over-length samples" in capsys.readouterr().out


class CappedImageProcessor:
    """Qwen2VL-style cap: shrink the image to size['longest_edge'] pixels, then grid math."""

    merge_size = 2

    def __init__(self, longest_edge=10**12):
        self.size = {"shortest_edge": 256, "longest_edge": longest_edge}

    def get_number_of_image_patches(self, height, width):
        scale = min(1.0, (self.size["longest_edge"] / (height * width)) ** 0.5)
        h = max(16, int(height * scale) // 16 * 16)
        w = max(16, int(width * scale) // 16 * 16)
        return (h // 16) * (w // 16)


def test_vllm_and_the_length_filter_share_one_pixel_cap(monkeypatch):
    """R-11: the colocate engine renders with the max_pixels the filter budgeted."""
    from trl.generation import vllm_generation

    from train import grpo
    from train.format import apply_max_pixels

    cap = 512 * 512
    processor = FakeProcessor()
    processor.image_processor = CappedImageProcessor()
    row = record("big", (2048, 1024))
    uncapped = rendered_length(processor, row)
    apply_max_pixels(processor, cap)
    assert rendered_length(processor, row) < uncapped

    captured = {}

    class FakeLLM:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(vllm_generation, "LLM", FakeLLM, raising=False)  # bound only with vLLM installed
    grpo.patch_vllm_max_pixels(cap)
    vllm_generation.LLM(model="some/model")
    assert captured["mm_processor_kwargs"] == {"max_pixels": cap}

    # The engine's processor counts the image tokens the filter budgeted for.
    engine_processor = CappedImageProcessor(captured["mm_processor_kwargs"]["max_pixels"])
    assert image_token_count(engine_processor, 2048, 1024) == image_token_count(
        processor.image_processor, 2048, 1024
    )

    # No --max-pixels: nothing is injected and both sides keep the checkpoint default.
    captured.clear()
    monkeypatch.setattr(vllm_generation, "LLM", FakeLLM, raising=False)
    grpo.patch_vllm_max_pixels(None)
    vllm_generation.LLM(model="some/model")
    assert "mm_processor_kwargs" not in captured


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def throughput_args(logging_steps):
    return SimpleNamespace(
        logging_steps=logging_steps,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        world_size=1,
    )


def test_throughput_callback_logs_every_logging_step(capsys):
    clock = FakeClock()
    callback = ThroughputCallback(clock=clock)
    args = throughput_args(logging_steps=2)
    control = SimpleNamespace()
    state = SimpleNamespace(global_step=0, num_input_tokens_seen=0)

    callback.on_train_begin(args, state, control)
    clock.advance(3.0)
    state.global_step = 1
    state.num_input_tokens_seen = 100
    callback.on_step_end(args, state, control)
    assert capsys.readouterr().out == ""  # not a logging step

    clock.advance(3.0)
    state.global_step = 2
    state.num_input_tokens_seen = 200
    callback.on_step_end(args, state, control)
    line = capsys.readouterr().out.strip()
    # 6 s over 2 steps; 2 steps x batch 2 = 4 samples, 200 tokens since the last line.
    assert line == "THROUGHPUT step=2 sec_per_step=3.00 samples_per_s=0.67 tokens_per_s=33.3"

    clock.advance(3.0)
    state.global_step = 4
    state.num_input_tokens_seen = 300
    callback.on_step_end(args, state, control)
    line = capsys.readouterr().out.strip()
    # 3 s over the 2 steps since the step-2 line, again 4 samples by config.
    assert line == "THROUGHPUT step=4 sec_per_step=1.50 samples_per_s=1.33 tokens_per_s=33.3"


def test_throughput_callback_every_overrides_logging_steps(capsys):
    clock = FakeClock()
    callback = ThroughputCallback(every=1, clock=clock)
    args = throughput_args(logging_steps=100)
    args.per_device_train_batch_size = 1
    callback.on_train_begin(args, SimpleNamespace(global_step=0, num_input_tokens_seen=0), SimpleNamespace())
    clock.advance(2.0)
    state = SimpleNamespace(global_step=1, num_input_tokens_seen=50)
    callback.on_step_end(args, state, SimpleNamespace())
    line = capsys.readouterr().out.strip()
    assert line == "THROUGHPUT step=1 sec_per_step=2.00 samples_per_s=0.50 tokens_per_s=25.0"
