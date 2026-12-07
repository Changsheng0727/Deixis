"""--include-ids for sft.py: train on a chosen set of record ids (hard-example arm)."""

import pytest

from train import sft


def record(record_id, source="src"):
    return {
        "id": record_id,
        "source": source,
        "image_sha": "sha1",
        "image_wh": [200, 100],
        "instruction": f"click {record_id}",
        "bbox_xyxy": [20, 10, 40, 30],
        "point": None,
        "negative_kind": None,
    }


def test_include_ids_defaults_to_off():
    args = sft.parse_args(["--mix", "m.yaml", "--ckpt-repo", "r"])
    assert args.include_ids is None
    args = sft.parse_args(["--mix", "m.yaml", "--ckpt-repo", "r", "--include-ids", "ids.jsonl"])
    assert args.include_ids.name == "ids.jsonl"


def test_filter_include_ids_keeps_only_the_listed_ids(tmp_path, capsys):
    path = tmp_path / "ids.jsonl"
    path.write_text('{"id": "r1"}\n"r3"\n')
    records = {"a": [record("r1", "a"), record("r2", "a")], "b": [record("r3", "b"), record("r4", "b")]}
    kept = sft.filter_include_ids(records, path)
    assert [entry["id"] for entry in kept["a"]] == ["r1"]
    assert [entry["id"] for entry in kept["b"]] == ["r3"]
    out = capsys.readouterr().out
    assert "DATA prompt_filter: kept 2 records, 0 listed ids not in the mix" in out
    assert "DATA include_ids kept per source: {'a': 1, 'b': 1}" in out
    path.write_text('{"id": "missing"}\n')
    with pytest.raises(ValueError, match="kept no records"):
        sft.filter_include_ids(records, path)


def test_build_datasets_filters_before_the_heldout_split(tmp_path, monkeypatch, capsys):
    records = [record(f"r{index}") for index in range(4)]
    mix = tmp_path / "mix.yaml"
    mix.write_text("src: 1.0\n")
    ids = tmp_path / "ids.jsonl"
    ids.write_text('{"id": "r1"}\n{"id": "r2"}\n')
    monkeypatch.setattr(sft, "shard_files", lambda api, repo, source: (["r.parquet"], ["i.parquet"]))
    monkeypatch.setattr(sft, "download_files", lambda repo, files, cache: [])
    monkeypatch.setattr(sft, "iter_records", lambda paths: iter(records))
    monkeypatch.setattr(
        sft, "drop_overlength", lambda by_source, processor, max_length, prompt_mode: by_source
    )
    args = sft.parse_args(
        [
            "--mix", str(mix), "--ckpt-repo", "r", "--data-cache", str(tmp_path / "cache"),
            "--include-ids", str(ids),
        ]
    )
    train_dataset, eval_dataset = sft.build_datasets(args, None, None)
    # Only the listed ids survive, and the held-out record is drawn from them.
    assert set(train_dataset.data.column("id").to_pylist()) <= {"r1", "r2"}
    assert eval_dataset is not None
    assert set(eval_dataset.data.column("id").to_pylist()) <= {"r1", "r2"}
    out = capsys.readouterr().out
    assert "DATA include_ids kept per source: {'src': 2}" in out
    assert "DATA train=1 heldout=1" in out
