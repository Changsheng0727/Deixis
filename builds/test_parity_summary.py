import json
from pathlib import Path

import pytest

from parity_summary import parse_variant_flags, summarize


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


def test_summarize_reports_hits_and_mean_distance(tmp_path: Path) -> None:
    reference = tmp_path / "reference.jsonl"
    predictions = tmp_path / "variant.jsonl"
    write_jsonl(
        reference,
        [
            {"id": "a", "correct": True, "prediction_normalized": [0.5, 0.5]},
            {"id": "b", "correct": False, "prediction_normalized": [0.1, 0.1]},
        ],
    )
    write_jsonl(
        predictions,
        [
            {"id": "a", "correct": True, "prediction_normalized": [0.5, 0.5]},
            {"id": "b", "correct": True, "prediction_normalized": [0.4, 0.1]},
        ],
    )

    summary = summarize(reference, {"all-q4f16": predictions})

    assert summary["reference"] == {
        "path": str(reference),
        "item_count": 2,
        "hits": 1,
    }
    variant = summary["variants"]["all-q4f16"]
    assert variant["quantized_hits"] == 2
    assert variant["bf16_hits"] == 1
    assert variant["mean_point_distance_normalized"] == pytest.approx(0.15)


def test_parse_variant_flags_parses_labels() -> None:
    variants = parse_variant_flags(["all-q4f16=/tmp/a.jsonl", "all-fp16=/tmp/b.jsonl"])

    assert variants == {
        "all-q4f16": Path("/tmp/a.jsonl"),
        "all-fp16": Path("/tmp/b.jsonl"),
    }


def test_parse_variant_flags_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="label=path"):
        parse_variant_flags(["all-q4f16"])
    with pytest.raises(ValueError, match="Duplicate variant label"):
        parse_variant_flags(["a=/tmp/1.jsonl", "a=/tmp/2.jsonl"])
