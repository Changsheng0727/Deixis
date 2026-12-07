"""Prompt filter: pass@8 hit rows from a fake generator, and the select step."""

from __future__ import annotations

import json

import pytest

from train import grpo, prompt_filter

BOX = [400.0, 400.0, 600.0, 600.0]  # grid xyxy
HIT = '{"x": 500, "y": 500}'
MISS = '{"x": 0, "y": 0}'
REFUSAL = '{"not_found": true}'


def example(box=BOX, point=None):
    return {"prompt": [{"role": "user", "content": []}], "images": [object()], "target_box": box, "target_point": point}


def test_record_hits_box_target():
    texts = [HIT, MISS, REFUSAL, "junk", HIT, MISS, HIT, MISS]
    assert prompt_filter.record_hits(example(), texts) == 3


def test_record_hits_absent_target_counts_refusals():
    texts = [REFUSAL, HIT, "junk", REFUSAL, MISS, REFUSAL, HIT, MISS]
    assert prompt_filter.record_hits(example(box=None), texts) == 3


def test_pass8_rows_with_a_fake_generator():
    items = [(f"r{index}", example()) for index in range(5)]
    calls = []

    def generate(prompts):
        calls.append(len(prompts))
        # Record r0 hits 0, r1 hits 8, the rest hit 3 of 8.
        start = sum(calls[:-1])
        answers = []
        for offset, _ in enumerate(prompts):
            hits = {0: 0, 1: 8}.get(start + offset, 3)
            answers.append([HIT] * hits + [MISS] * (8 - hits))
        return answers

    rows = prompt_filter.pass8_rows(items, generate, num_generations=8, batch_size=3)
    assert calls == [3, 2]  # chunked
    assert rows == [
        {"id": "r0", "hits": 0},
        {"id": "r1", "hits": 8},
        {"id": "r2", "hits": 3},
        {"id": "r3", "hits": 3},
        {"id": "r4", "hits": 3},
    ]


def test_pass8_rows_rejects_wrong_answer_counts():
    def generate(prompts):
        return [[HIT] for _ in prompts]  # one answer instead of 8

    with pytest.raises(ValueError, match="expected 8"):
        prompt_filter.pass8_rows([("r0", example())], generate, num_generations=8)


def test_select_ids_writes_the_grpo_filter(tmp_path, capsys):
    hits = tmp_path / "hits.jsonl"
    hits.write_text(
        '{"id": "always", "hits": 8}\n'
        '{"id": "some", "hits": 3}\n'
        '{"id": "never", "hits": 0}\n'
        '\n'
        '{"id": "also", "hits": 5}\n'
    )
    out = tmp_path / "filter.jsonl"
    assert prompt_filter.select_ids(hits, out) == ["some", "also"]
    assert "FILTER kept 2/4 records with 1 <= hits <= 7" in capsys.readouterr().out
    # The file is exactly what grpo.py --prompt-filter reads.
    assert grpo.load_prompt_filter(out) == {"some", "also"}
    for bad in ("not json", '{"id": "x"}', '{"hits": 3}', '{"id": "x", "hits": 9}', '{"id": "x", "hits": true}'):
        hits.write_text(bad + "\n")
        with pytest.raises(ValueError):
            prompt_filter.select_ids(hits, out)
    hits.write_text('{"id": "a", "hits": 0}\n{"id": "b", "hits": 8}\n')
    with pytest.raises(ValueError, match="no record"):
        prompt_filter.select_ids(hits, out)


def test_main_select(tmp_path):
    hits = tmp_path / "hits.jsonl"
    hits.write_text('{"id": "some", "hits": 3}\n{"id": "never", "hits": 0}\n')
    out = tmp_path / "filter.jsonl"
    assert prompt_filter.main(["select", "--hits", str(hits), "--out", str(out)]) == 0
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["some"]


def test_select_ids_with_min_max_bounds(tmp_path):
    hits = tmp_path / "hits.jsonl"
    hits.write_text(
        '{"id": "never", "hits": 0}\n'
        '{"id": "h1", "hits": 1}\n'
        '{"id": "h2", "hits": 2}\n'
        '{"id": "h3", "hits": 3}\n'
        '{"id": "h4", "hits": 4}\n'
        '{"id": "always", "hits": 8}\n'
    )
    out = tmp_path / "hard.jsonl"
    # The hard set of the brief: records the base solves 1 to 3 times out of 8.
    assert prompt_filter.select_ids(hits, out, min_hits=1, max_hits=3) == ["h1", "h2", "h3"]
    assert grpo.load_prompt_filter(out) == {"h1", "h2", "h3"}
    # Defaults keep the original 0 < hits < num_generations behaviour.
    assert prompt_filter.select_ids(hits, out) == ["h1", "h2", "h3", "h4"]
    with pytest.raises(ValueError, match="min_hits"):
        prompt_filter.select_ids(hits, out, min_hits=4, max_hits=2)
    with pytest.raises(ValueError, match="no record"):
        prompt_filter.select_ids(hits, out, min_hits=5, max_hits=7)


def test_writers_create_the_parent_directory(tmp_path):
    hits = tmp_path / "pass8" / "hits.jsonl"
    prompt_filter.write_hits([{"id": "a", "hits": 2}], hits)
    assert hits.read_text() == '{"id": "a", "hits": 2}\n'
    out = tmp_path / "nested" / "filter.jsonl"
    assert prompt_filter.select_ids(hits, out) == ["a"]
    assert grpo.load_prompt_filter(out) == {"a"}


def test_main_select_passes_the_bounds(tmp_path):
    hits = tmp_path / "hits.jsonl"
    hits.write_text('{"id": "a", "hits": 1}\n{"id": "b", "hits": 5}\n')
    out = tmp_path / "out" / "filter.jsonl"
    argv = ["select", "--hits", str(hits), "--out", str(out), "--min-hits", "1", "--max-hits", "3"]
    assert prompt_filter.main(argv) == 0
    assert [json.loads(line)["id"] for line in out.read_text().splitlines()] == ["a"]
