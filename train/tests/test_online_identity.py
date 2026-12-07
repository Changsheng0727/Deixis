"""Online proof that trainer and harness render identical chat text.

Skipped by default; run with DEIXIS_ONLINE_TEST=1. Downloads only the Holo
processor (tokenizer and template files, no weights) into train/.cache.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from train import format as fmt
from train.tests.test_format import box_record

pytestmark = pytest.mark.skipif(
    os.environ.get("DEIXIS_ONLINE_TEST") != "1",
    reason="downloads the Holo processor (no weights)",
)

MODEL = "Hcompany/Holo-3.1-0.8B"
REVISION = "72da4c53b351eb60e10a7022279019633c479292"
CACHE = Path(__file__).resolve().parents[1] / ".cache" / "hf"


def test_rendered_chat_text_matches_harness():
    from transformers import AutoProcessor
    from trl.data_utils import apply_chat_template as trl_apply_chat_template

    processor = AutoProcessor.from_pretrained(
        MODEL, revision=REVISION, cache_dir=str(CACHE), token=False
    )
    record = box_record()
    example = fmt.build_example(record, image=None)

    # TRL path: prompt rendered from our example with chat_template_kwargs.
    rendered = trl_apply_chat_template(example, processor)

    # Harness path: generate_batch's conversation and template call.
    conversations = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "url": "/tmp/x.png"},
                    {"type": "text", "text": fmt.build_prompt(record["instruction"])},
                ],
            }
        ]
    ]
    harness_text = processor.apply_chat_template(
        conversations,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if isinstance(harness_text, list):
        harness_text = harness_text[0]

    assert rendered["prompt"] == harness_text
    assert rendered["completion"].startswith('{"x": 200, "y": 375}')
    assert len(rendered["completion"]) > len('{"x": 200, "y": 375}')  # end-of-turn token supervised
