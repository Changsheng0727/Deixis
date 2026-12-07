import json
from pathlib import Path

import pytest

from parity_items import reference_rows, select_ids

SUBSET = Path(__file__).parent.parent / "harness" / "subsets" / "sspro_400.json"


def test_select_ids_takes_an_even_stride(tmp_path: Path) -> None:
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps({"ids": [f"id-{index:03d}" for index in range(40)]}))

    assert select_ids(subset, 4) == ["id-000", "id-010", "id-020", "id-030"]


def test_select_ids_accepts_a_bare_list(tmp_path: Path) -> None:
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps(["b", "a", "c", "d"]))

    assert select_ids(subset, 2) == ["a", "c"]


def test_select_ids_rejects_a_short_subset(tmp_path: Path) -> None:
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps(["a"]))

    with pytest.raises(ValueError, match="fewer than"):
        select_ids(subset, 2)


def test_select_ids_from_the_real_subset() -> None:
    ids = select_ids(SUBSET, 20)

    assert len(ids) == 20
    assert len(set(ids)) == 20
    assert ids[0] == "android_studio_macos_10"
    assert ids[1] == "autocad_windows_1"


def test_reference_rows_follows_the_id_order(tmp_path: Path) -> None:
    full = tmp_path / "full.jsonl"
    rows = [
        {"id": "b", "correct": False},
        {"id": "a", "correct": True},
        {"id": "c", "correct": True},
    ]
    full.write_text("".join(json.dumps(row) + "\n" for row in rows))

    selected = reference_rows(full, ["c", "a"])

    assert [row["id"] for row in selected] == ["c", "a"]


def test_reference_rows_rejects_a_missing_id(tmp_path: Path) -> None:
    full = tmp_path / "full.jsonl"
    full.write_text(json.dumps({"id": "a", "correct": True}) + "\n")

    with pytest.raises(ValueError, match="missing ids"):
        reference_rows(full, ["a", "b"])
