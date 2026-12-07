"""Answer-only loss mask through the real TRL vision collator.

Uses a fake processor (character-free word tokenizer, deterministic chat
template) so the test runs offline; what is under test is TRL's
DataCollatorForVisionLanguageModeling prompt-completion path with our example
shape, plus the chat_template_kwargs passthrough.
"""

from __future__ import annotations

import json
import re

import torch
from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

from train import format as fmt
from train.tests.test_format import box_record


class FakeTokenizer:
    pad_token_id = 0
    pad_token = "<pad>"


class FakeProcessor:
    """Mimics the Qwen processor surface the TRL collator uses."""

    def __init__(self):
        self.tokenizer = FakeTokenizer()
        self.template_kwargs = []
        self._vocab = {"<pad>": 0}

    def _ids(self, text):
        ids = []
        for token in re.findall(r"\w+|[^\w\s]", text):
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab)
            ids.append(self._vocab[token])
        return ids

    @staticmethod
    def _render(messages):
        out = ""
        for message in messages:
            out += f"<|{message['role']}|>"
            for block in message["content"]:
                out += "<|img|>" if block["type"] == "image" else block["text"]
            out += "<|end|>"
        return out

    def apply_chat_template(
        self,
        messages,
        tools=None,
        tokenize=False,
        add_generation_prompt=False,
        continue_final_message=False,
        **kwargs,
    ):
        assert tokenize is False
        self.template_kwargs.append(kwargs)
        text = self._render(messages)
        if continue_final_message:
            text = text[: -len("<|end|>")]
        if add_generation_prompt:
            text += "<|assistant|>"
        return text

    def __call__(self, images=None, text=None, return_tensors=None, **kwargs):
        assert return_tensors == "pt"
        assert kwargs.get("add_special_tokens") is False
        rows = [self._ids(t) for t in text]
        width = max(len(row) for row in rows)
        pad_side = kwargs.get("padding_side", "right")
        input_ids, attention_mask = [], []
        for row in rows:
            pad = [0] * (width - len(row))
            if pad_side == "left":
                input_ids.append(pad + row)
                attention_mask.append([0] * len(pad) + [1] * len(row))
            else:
                input_ids.append(row + pad)
                attention_mask.append([1] * len(row) + [0] * len(pad))
        batch = {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
        }
        if images is not None:
            flat = [image for group in images for image in group]
            batch["pixel_values"] = torch.ones(len(flat), 3, 4, 4)
            batch["image_grid_thw"] = torch.ones(len(flat), 3, dtype=torch.long)
        return batch


def collator_batch():
    processor = FakeProcessor()
    collator = DataCollatorForVisionLanguageModeling(
        processor=processor,
        max_length=None,
        completion_only_loss=True,
    )
    record = box_record()
    first = fmt.build_example(record, image="img-a")
    second_record = box_record()
    second_record["instruction"] = "Open the settings panel now"
    second_record["point"] = [50.0, 40.0]
    second_record["bbox_xyxy"] = None
    second = fmt.build_example(second_record, image="img-b")
    batch = collator([first, second])
    answers = [
        json.dumps({"x": 200, "y": 375}),
        json.dumps({"x": 50, "y": 50}),
    ]
    instructions = [record["instruction"], second_record["instruction"]]
    return processor, batch, answers, instructions


def test_answer_only_loss_mask():
    processor, batch, answers, instructions = collator_batch()
    assert set(batch) >= {"input_ids", "attention_mask", "labels", "pixel_values"}
    assert batch["pixel_values"].shape[0] == 2

    for row, (answer, instruction) in enumerate(zip(answers, instructions)):
        labels = batch["labels"][row]
        mask = batch["attention_mask"][row]
        input_ids = batch["input_ids"][row]

        # Padding is never supervised.
        assert (labels[mask == 0] == -100).all()

        # Exactly the completion tokens are supervised, in order. TRL renders
        # the completion as the suffix of the full conversation, so the
        # template's end-of-turn token is supervised too (the model must learn
        # to stop after the JSON).
        supervised = labels[labels != -100]
        expected = torch.tensor(processor._ids(answer + "<|end|>"))
        assert supervised.tolist() == expected.tolist()
        assert (labels[labels != -100] == input_ids[labels != -100]).all()

        # The prompt (instruction and image placeholder) is fully masked.
        prompt_ids = torch.tensor(processor._ids(fmt.build_prompt(instruction)))
        flat = input_ids[mask == 1]
        matches = (flat.unfold(0, len(prompt_ids), 1) == prompt_ids).all(dim=1)
        assert matches.any(), "prompt tokens missing from the batch"
        first_prompt = int(matches.nonzero()[0])
        assert (labels[first_prompt : first_prompt + len(prompt_ids)] == -100).all()


def test_chat_template_kwargs_reach_the_template():
    processor, _, _, _ = collator_batch()
    assert processor.template_kwargs
    assert all(kwargs.get("enable_thinking") is False for kwargs in processor.template_kwargs)
