import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import eval_screenspot_pro
import rescore
from eval_screenspot_pro import (
    GROUNDING_SCHEMA,
    NOT_FOUND,
    REFUSAL_SCHEMA,
    build_prompt,
    category_accuracy,
    cluster_vote,
    generate_batch_vllm,
    generate_samples_vllm,
    hit_test,
    holo_point_to_normalized,
    load_sample_params,
    load_subset_ids,
    load_vllm_model,
    make_record,
    map_crop_point,
    medoid,
    metrics_log_fields,
    near_miss_metrics,
    normalize_bbox,
    parse_answer,
    parse_args,
    point_in_polygon,
    refusal_metrics,
    score_examples,
    stratified_subset,
    subset_examples,
    target_hit,
    vote_metrics,
    zoom_box,
    zoom_fields,
)


def test_parse_json_point():
    assert parse_answer('{"x": 125, "y": 990}') == (125, 990)


def test_parse_point_from_fenced_response():
    answer = 'Result:\n```json\n{"x": 500, "y": 250}\n```'
    assert parse_answer(answer) == (500, 250)


def test_parse_rejects_invalid_coordinates():
    assert parse_answer('{"x": -1, "y": 40}') is None
    assert parse_answer('{"x": 1001, "y": 40}') is None
    assert parse_answer('{"x": 1.5, "y": 40}') is None
    assert parse_answer('{"x": true, "y": 40}') is None
    assert parse_answer("no point") is None


def test_holo_coordinates_convert_to_normalized_space():
    assert holo_point_to_normalized((500, 250)) == (0.5, 0.25)
    assert holo_point_to_normalized((1000, 0)) == (1.0, 0.0)
    assert holo_point_to_normalized(None) is None


def test_pixel_bbox_uses_width_then_height():
    assert normalize_bbox((100, 200, 300, 600), (1000, 800)) == (
        0.1,
        0.25,
        0.3,
        0.75,
    )


def test_hit_test_includes_box_edges():
    bbox = (100, 200, 300, 600)
    image_size = (1000, 800)
    assert hit_test((0.2, 0.5), bbox, image_size)
    assert hit_test((0.1, 0.25), bbox, image_size)
    assert hit_test((0.3, 0.75), bbox, image_size)
    assert not hit_test((0.31, 0.5), bbox, image_size)
    assert not hit_test(None, bbox, image_size)


def test_engine_defaults_and_engine_specific_batch_size(monkeypatch):
    monkeypatch.delenv("HARNESS_ENGINE", raising=False)
    monkeypatch.delenv("HARNESS_BATCH_SIZE", raising=False)

    args = parse_args([])

    assert args.engine == "vllm"
    assert args.batch_size == 32

    args = parse_args(["--engine", "transformers"])

    assert args.engine == "transformers"
    assert args.batch_size == 1


def test_environment_variables_set_argparse_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("HARNESS_LIMIT", "50")
    monkeypatch.setenv("HARNESS_MAX_PIXELS", "1280000")
    monkeypatch.setenv("HARNESS_MODEL", "org/model")
    monkeypatch.setenv("HARNESS_REVISION", "abc123")
    monkeypatch.setenv("HARNESS_OUT", str(tmp_path / "results"))
    monkeypatch.setenv("HARNESS_BATCH_SIZE", "4")
    monkeypatch.setenv("HARNESS_ENGINE", "transformers")

    args = parse_args([])

    assert args.limit == 50
    assert args.max_pixels == 1280000
    assert args.model == "org/model"
    assert args.revision == "abc123"
    assert args.out == tmp_path / "results"
    assert args.batch_size == 4
    assert args.engine == "transformers"

    cli_args = parse_args(["--limit", "3", "--model", "cli/model"])
    assert cli_args.limit == 3
    assert cli_args.model == "cli/model"
    assert cli_args.max_pixels == 1280000


def test_score_examples_resumes_from_existing_jsonl(tmp_path):
    jsonl_path = tmp_path / "out.jsonl"
    jsonl_path.write_text(
        '{"id": "done", "correct": true}\n{"id": "partial"', encoding="utf-8"
    )
    examples = [
        {
            "id": item_id,
            "img_filename": f"{item_id}.png",
            "instruction": "click the button",
            "application": "app",
            "group": "group",
            "platform": "platform",
            "ui_type": "text",
            "bbox": [0, 0, 10, 10],
            "img_size": [10, 10],
        }
        for item_id in ("done", "next-1", "next-2")
    ]
    scored_ids = []

    def fake_scorer(batch):
        if scored_ids:
            assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == 2
        scored_ids.extend(example["id"] for example in batch)
        return ['{"x": 500, "y": 500}' for _ in batch]

    records = score_examples(examples, fake_scorer, jsonl_path, batch_size=1)

    assert scored_ids == ["next-1", "next-2"]
    assert [record["id"] for record in records] == ["done", "next-1", "next-2"]
    assert [json.loads(line)["id"] for line in jsonl_path.read_text().splitlines()] == [
        "done",
        "next-1",
        "next-2",
    ]


def test_zoom_box_is_clamped_to_image_edges():
    size = (3840, 2160)
    assert zoom_box((0.5, 0.5), size, 3) == [1280, 720, 2560, 1440]
    assert zoom_box((0.0, 0.0), size, 3) == [0, 0, 1280, 720]
    assert zoom_box((1.0, 1.0), size, 3) == [2560, 1440, 3840, 2160]
    assert zoom_box((0.1, 0.9), (1001, 601), 3) == [0, 401, 333, 601]


def test_crop_point_maps_back_to_full_image_pixels():
    box = (100, 200, 300, 600)
    assert map_crop_point((0.0, 0.0), box) == [100, 200]
    assert map_crop_point((1.0, 1.0), box) == [300, 600]
    assert map_crop_point((0.5, 0.25), box) == [200, 300]


def test_parse_args_zoom_defaults_and_env(monkeypatch):
    monkeypatch.delenv("HARNESS_ZOOM", raising=False)
    monkeypatch.delenv("HARNESS_ZOOM_FACTOR", raising=False)

    args = parse_args([])

    assert args.zoom is False
    assert args.zoom_factor == 3

    monkeypatch.setenv("HARNESS_ZOOM", "1")
    monkeypatch.setenv("HARNESS_ZOOM_FACTOR", "4")

    args = parse_args([])

    assert args.zoom is True
    assert args.zoom_factor == 4
    assert parse_args(["--zoom"]).zoom is True
    assert parse_args(["--zoom-factor", "2"]).zoom_factor == 2


def gradient_image(path, size):
    image = Image.new("RGB", size)
    image.putdata([(x, y, 0) for y in range(size[1]) for x in range(size[0])])
    image.save(path)
    return str(path)


ZOOM_PASS1 = {
    "click a": '{"x": 500, "y": 500}',
    "click b": '{"x": 0, "y": 0}',
    "click c": "no point",
    "click d": '{"x": 200, "y": 400}',
    "click e": '{"x": 900, "y": 900}',
}
ZOOM_PASS2 = {
    "click a": '{"x": 900, "y": 500}',
    "click b": '{"x": 1000, "y": 1000}',
    "click d": "no point",
    "click e": '{"x": 700, "y": 500}',
}
ZOOM_BBOX = {
    "a": [18, 6, 20, 12],
    "b": [0, 0, 2, 2],
    "c": [0, 0, 1, 1],
    "d": [5, 6, 7, 8],
    "e": [26, 14, 28, 16],
}


def zoom_examples():
    return [
        {
            "id": item_id,
            "img_filename": f"{item_id}.png",
            "instruction": f"click {item_id}",
            "application": "app",
            "group": "CAD" if item_id < "c" else "Dev",
            "platform": "macos",
            "ui_type": "text" if item_id != "b" else "icon",
            "bbox": ZOOM_BBOX[item_id],
            "img_size": [30, 18],
        }
        for item_id in "abcde"
    ]


class FakeEngine:
    """Answer pass-1 items and crop items from two tables and record every call."""

    def __init__(self):
        self.calls = []
        self.crops = []

    def __call__(self, batch):
        self.calls.append([item["instruction"] for item in batch])
        if "image_path" not in batch[0]:
            return [ZOOM_PASS1[item["instruction"]] for item in batch]
        for item in batch:
            with Image.open(item["image_path"]) as crop:
                self.crops.append(
                    (
                        item["instruction"],
                        item["image_path"],
                        crop.size,
                        crop.getpixel((0, 0)),
                        crop.getpixel((crop.width - 1, crop.height - 1)),
                    )
                )
        return [ZOOM_PASS2[item["instruction"]] for item in batch]


def zoom_fixture(monkeypatch, tmp_path):
    path = gradient_image(tmp_path / "screen.png", (30, 18))
    monkeypatch.setattr(
        eval_screenspot_pro, "load_dataset_image", lambda example: path
    )
    return FakeEngine()


def test_score_examples_zoom_crops_each_chunk_and_scores_both_passes(
    monkeypatch, tmp_path
):
    engine = zoom_fixture(monkeypatch, tmp_path)
    jsonl_path = tmp_path / "out.jsonl"

    records = score_examples(
        zoom_examples(), engine, jsonl_path, batch_size=2, zoom_factor=3
    )

    assert engine.calls == [
        ["click a", "click b"],
        ["click a", "click b"],
        ["click c", "click d"],
        ["click d"],
        ["click e"],
        ["click e"],
    ]
    assert [crop[0:1] + crop[2:] for crop in engine.crops] == [
        ("click a", (10, 6), (10, 6, 0), (19, 11, 0)),
        ("click b", (10, 6), (0, 0, 0), (9, 5, 0)),
        ("click d", (10, 6), (1, 4, 0), (10, 9, 0)),
        ("click e", (10, 6), (20, 12, 0), (29, 17, 0)),
    ]
    assert not any(Path(crop[1]).exists() for crop in engine.crops)
    by_id = {record["id"]: record for record in records}

    assert [by_id[item_id]["correct_pass1"] for item_id in "abcde"] == [
        False,
        True,
        False,
        True,
        False,
    ]
    assert [record["correct"] for record in records] == [
        True,
        False,
        False,
        True,
        True,
    ]
    assert by_id["a"]["pass1_point"] == [15.0, 9.0]
    assert by_id["a"]["zoom_box_xyxy"] == [10, 6, 20, 12]
    assert by_id["a"]["final_point"] == [19.0, 9.0]
    assert by_id["a"]["prediction_normalized"] == pytest.approx([19 / 30, 0.5])
    assert by_id["b"]["zoom_box_xyxy"] == [0, 0, 10, 6]
    assert by_id["b"]["final_point"] == [10.0, 6.0]
    assert by_id["e"]["zoom_box_xyxy"] == [20, 12, 30, 18]
    assert by_id["e"]["final_point"] == [27.0, 15.0]

    missed = by_id["c"]
    assert missed["pass1_point"] is None
    assert missed["zoom_box_xyxy"] is None
    assert missed["raw_answer_pass2"] is None
    assert missed["final_point"] is None
    assert missed["prediction_normalized"] is None

    kept = by_id["d"]
    assert kept["raw_answer_pass2"] == "no point"
    assert kept["final_point"] == pytest.approx([6.0, 7.2])
    assert kept["prediction_normalized"] == pytest.approx([0.2, 0.4])

    assert by_id["a"]["raw_answer"] == ZOOM_PASS1["click a"]
    assert by_id["a"]["holo_point_0_1000"] == [500, 500]
    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert all("correct_pass1" in json.loads(line) for line in lines)


def metric_records():
    base = {
        "bbox_xyxy_pixels": [100, 100, 200, 200],
        "img_size_wh": [1000, 500],
        "group": "CAD",
        "ui_type": "text",
    }
    return [
        dict(base, prediction_normalized=[0.15, 0.3], correct=True),
        dict(
            base,
            prediction_normalized=[0.212, 0.3],
            correct=False,
            group="Dev",
            ui_type="icon",
        ),
        dict(base, prediction_normalized=[0.1, 0.6], correct=False, group="Dev"),
        dict(base, prediction_normalized=None, correct=False),
    ]


def test_near_miss_metrics_counts_hits_by_distance_to_the_box():
    metrics = near_miss_metrics(metric_records())

    assert (
        metrics["accuracy_percent"],
        metrics["correct"],
        metrics["item_count"],
    ) == (25.0, 1, 4)
    assert {key: rate["correct"] for key, rate in metrics["within_px"].items()} == {
        "10": 1,
        "25": 2,
        "50": 2,
        "100": 3,
    }
    width_rates = metrics["within_width_percent"]
    assert {key: rate["correct"] for key, rate in width_rates.items()} == {
        "1": 1,
        "2": 2,
        "5": 2,
    }
    assert metrics["within_px"]["25"]["accuracy_percent"] == 50.0
    assert metrics["median_miss_distance_px"] == pytest.approx(56.0)
    assert metrics["group_accuracy"]["CAD"] == {
        "correct": 1,
        "item_count": 2,
        "accuracy": 0.5,
        "accuracy_percent": 50.0,
    }
    assert metrics["ui_type_accuracy"]["icon"]["accuracy_percent"] == 0.0
    assert metrics["ui_type_accuracy"]["text"]["accuracy_percent"] == 33.3


def test_rescore_reproduces_the_metrics_without_touching_the_file(tmp_path, capsys):
    records = metric_records()
    for record in records:
        record["correct_pass1"] = record["correct"]
    lines = [json.dumps(record) for record in records]
    path = tmp_path / "out.jsonl"
    path.write_text("\n".join(lines) + "\n" + lines[0][:-5], encoding="utf-8")
    before = path.read_bytes()

    assert rescore.main([str(path)]) == 0

    assert path.read_bytes() == before
    line, block = capsys.readouterr().out.split("\n", 1)
    assert line == (
        "SCREENSPOT_PRO accuracy=25.0% items=4 hit_le_10px=25.0% hit_le_25px=50.0% "
        "hit_le_50px=50.0% hit_le_100px=75.0% hit_le_1pct_width=25.0% "
        "hit_le_2pct_width=50.0% hit_le_5pct_width=50.0% median_miss_px=56.0 "
        "group_CAD=50.0% group_Dev=0.0% ui_type_icon=0.0% ui_type_text=33.3% "
        "pass1_accuracy=25.0%"
    )
    metrics = json.loads(block)
    assert metrics["near_miss"] == near_miss_metrics(records)
    assert metrics["near_miss_pass1"]["accuracy_percent"] == 25.0


def test_record_without_zoom_keeps_the_existing_fields():
    record = make_record(zoom_examples()[0], ZOOM_PASS1["click a"])

    assert list(record) == [
        "id",
        "img_filename",
        "instruction",
        "application",
        "group",
        "platform",
        "ui_type",
        "bbox_xyxy_pixels",
        "img_size_wh",
        "holo_point_0_1000",
        "prediction_normalized",
        "raw_answer",
        "correct",
    ]
    assert record["correct"] is False


def test_vllm_engine_sends_the_crop_with_the_same_prompt(monkeypatch, tmp_path):
    path = gradient_image(tmp_path / "screen.png", (30, 18))
    monkeypatch.setattr(eval_screenspot_pro, "load_dataset_image", lambda example: path)

    class FakeVllm:
        def chat(self, conversations, sampling_params, **chat_kwargs):
            self.conversations = conversations
            self.chat_kwargs = chat_kwargs
            return [
                SimpleNamespace(outputs=[SimpleNamespace(text='{"x": 1, "y": 2}')])
                for _ in conversations
            ]

    llm = FakeVllm()
    crop = {"instruction": "click a", "image_path": path}

    answers = generate_batch_vllm([zoom_examples()[0], crop], llm, None, None)

    assert answers == ['{"x": 1, "y": 2}'] * 2
    assert llm.chat_kwargs == {"chat_template_kwargs": {"enable_thinking": False}}
    for conversation in llm.conversations:
        image, text = conversation[0]["content"]
        assert image["type"] == "image_pil"
        assert image["image_pil"].size == (30, 18)
        assert text == {"type": "text", "text": build_prompt("click a")}


def fake_runtime(monkeypatch, examples, engine, sampler=None):
    monkeypatch.setattr(
        eval_screenspot_pro,
        "require_supported_gpu",
        lambda: (SimpleNamespace(__version__="0.0"), "Fake GPU"),
    )
    replacements = {
        "ensure_runtime_packages": lambda engine: None,
        "has_lora_adapter": lambda model_ref: False,
        "load_benchmark_examples": lambda benchmark, cache_dir, **kwargs: examples,
        "load_vllm_model": lambda model, revision, schema: (object(), None),
        "load_sample_params": lambda samples, temperature, schema: SimpleNamespace(
            n=samples, temperature=temperature
        ),
        "generate_batch_vllm": lambda batch, *args: engine(batch),
    }
    if sampler is not None:

        def fake_sampler(batch, model, params, max_pixels, prompt_mode, task):
            return sampler(batch, params)

        replacements["generate_samples_vllm"] = fake_sampler
    for name, replacement in replacements.items():
        monkeypatch.setattr(eval_screenspot_pro, name, replacement)


def test_main_zoom_run_reports_both_scores(monkeypatch, tmp_path, capsys):
    engine = zoom_fixture(monkeypatch, tmp_path)
    fake_runtime(monkeypatch, zoom_examples(), engine)
    out = tmp_path / "zoom" / "out"

    assert eval_screenspot_pro.main(["--zoom", "--out", str(out)]) == 0

    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["accuracy_percent"] == 60.0
    assert summary["zoom"] is True
    assert summary["zoom_factor"] == 3
    assert summary["near_miss"]["accuracy_percent"] == 60.0
    assert summary["near_miss_pass1"]["accuracy_percent"] == 40.0
    dev = summary["near_miss_pass1"]["group_accuracy"]["Dev"]
    assert dev["accuracy_percent"] == 33.3
    assert summary["application_group_accuracy"]["CAD"]["accuracy_percent"] == 50.0
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith("SCREENSPOT_PRO accuracy=60.0% items=5 elapsed=")
    assert " engine=vllm gpu=Fake GPU hit_le_10px=" in line
    assert line.endswith("pass1_accuracy=40.0%")


def test_main_without_zoom_reports_one_score(monkeypatch, tmp_path, capsys):
    engine = zoom_fixture(monkeypatch, tmp_path)
    fake_runtime(monkeypatch, zoom_examples(), engine)
    out = tmp_path / "plain" / "out"

    assert eval_screenspot_pro.main(["--out", str(out)]) == 0

    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["accuracy_percent"] == 40.0
    assert summary["zoom"] is False
    assert summary["zoom_factor"] is None
    assert summary["near_miss_pass1"] is None
    assert summary["samples"] is None
    assert summary["sampling"] is None
    assert summary["vote_radius"] is None
    assert summary["vote"] is None
    assert summary["near_miss"]["accuracy_percent"] == 40.0
    assert "pass1_accuracy" not in capsys.readouterr().out.splitlines()[-1]
    assert all(
        "correct_pass1" not in json.loads(line)
        for line in out.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
    )


def test_main_zoom_refuses_records_from_a_run_without_zoom(monkeypatch, tmp_path):
    engine = zoom_fixture(monkeypatch, tmp_path)
    fake_runtime(monkeypatch, zoom_examples(), engine)
    out = tmp_path / "mixed" / "out"
    out.with_suffix(".jsonl").parent.mkdir()
    record = make_record(zoom_examples()[0], ZOOM_PASS1["click a"])
    out.with_suffix(".jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="run without zoom"):
        eval_screenspot_pro.main(["--zoom", "--out", str(out)])




VOTE_KEYS = (
    "greedy_point",
    "sample_points",
    "vote_point",
    "correct_greedy",
    "correct_medoid",
)
VOTE_GREEDY = {
    "click a": '{"x": 790, "y": 210}',
    "click b": '{"x": 880, "y": 420}',
    "click c": '{"x": 190, "y": 200}',
    "click d": '{"x": 100, "y": 100}',
    "click r": '{"x": 560, "y": 100}',
}
VOTE_SAMPLES = {
    "click a": [
        '{"x": 350, "y": 300}',
        '{"x": 800, "y": 200}',
        '{"x": 352, "y": 300}',
        '{"x": 348, "y": 310}',
    ],
    "click b": [
        '{"x": 100, "y": 100}',
        '{"x": 119, "y": 100}',
        '{"x": 900, "y": 800}',
        '{"x": 905, "y": 800}',
    ],
    "click c": [
        '{"x": 200, "y": 200}',
        '{"x": 240, "y": 200}',
        '{"x": 210, "y": 200}',
        "no point",
    ],
    "click d": ["no point"] * 4,
    "click r": [
        '{"x": 300, "y": 100}',
        '{"x": 310, "y": 100}',
        '{"x": 500, "y": 100}',
        '{"x": 530, "y": 100}',
        '{"x": 560, "y": 100}',
    ],
}
VOTE_BBOX = {
    "a": [300, 100, 400, 200],
    "b": [890, 390, 910, 410],
    "c": [205, 90, 215, 110],
    "d": [450, 200, 550, 300],
}


def sample_answers(*holo_points):
    return [json.dumps({"x": x, "y": y}) for x, y in holo_points]


def vote_examples():
    return [
        {
            "id": item_id,
            "img_filename": f"{item_id}.png",
            "instruction": f"click {item_id}",
            "application": "app",
            "group": "CAD" if item_id < "c" else "Dev",
            "platform": "macos",
            "ui_type": "text",
            "bbox": VOTE_BBOX[item_id],
            "img_size": [1000, 500],
        }
        for item_id in "abcd"
    ]


def greedy_engine(batch):
    return [VOTE_GREEDY[item["instruction"]] for item in batch]


class FakeSampler:
    """Answer each item from the sample table and record every call."""

    def __init__(self):
        self.calls = []
        self.params = []

    def __call__(self, batch, params=None):
        self.calls.append([item["instruction"] for item in batch])
        self.params.append(params)
        return [VOTE_SAMPLES[item["instruction"]] for item in batch]


def verdicts(record):
    return record["correct"], record["correct_greedy"], record["correct_medoid"]


def test_parse_args_samples_defaults_and_env(monkeypatch):
    for name in ("HARNESS_SAMPLES", "HARNESS_TEMPERATURE", "HARNESS_VOTE_RADIUS"):
        monkeypatch.delenv(name, raising=False)

    args = parse_args([])

    assert args.samples is None
    assert args.temperature == 0.7
    assert args.vote_radius is None

    monkeypatch.setenv("HARNESS_SAMPLES", "8")
    monkeypatch.setenv("HARNESS_TEMPERATURE", "0.5")
    monkeypatch.setenv("HARNESS_VOTE_RADIUS", "30")

    args = parse_args([])

    assert (args.samples, args.temperature, args.vote_radius) == (8, 0.5, 30)
    assert parse_args(["--samples", "3"]).samples == 3
    assert parse_args(["--temperature", "0.9"]).temperature == 0.9
    assert parse_args(["--vote-radius", "12"]).vote_radius == 12


def test_cluster_vote_picks_the_dense_cluster_over_a_lone_greedy_outlier():
    samples = [(350, 150), (800, 100), (352, 150), (348, 155)]

    assert samples[cluster_vote(samples, 20, greedy=(790, 105))] == (352, 150)


def test_cluster_vote_breaks_ties_toward_the_greedy_answer():
    samples = [(0, 0), (10, 0), (100, 0), (110, 0)]

    assert samples[cluster_vote(samples, 20, greedy=(102, 0))] == (100, 0)
    assert samples[cluster_vote(samples, 20, greedy=(-3, 0))] == (0, 0)
    assert samples[cluster_vote(samples, 20)] == (0, 0)
    assert cluster_vote([], 20) is None


def test_cluster_vote_radius_is_in_pixels():
    samples = [(0, 0), (12, 0), (24, 0)]

    assert samples[cluster_vote(samples, 12, greedy=(-5, 0))] == (12, 0)
    assert samples[cluster_vote(samples, 11.9, greedy=(-5, 0))] == (0, 0)


def test_medoid_is_the_sample_closest_to_the_others():
    samples = [(0, 0), (10, 0), (40, 0), (900, 900)]

    assert samples[medoid(samples)] == (10, 0)
    assert medoid([]) is None


RADIUS_POINTS = [(300, 100), (310, 100), (500, 100), (530, 100), (560, 100)]


def radius_example(bbox=(0, 0, 1000, 1000)):
    return {
        "id": "r",
        "img_filename": "r.png",
        "instruction": "click r",
        "application": "app",
        "group": "CAD",
        "platform": "macos",
        "ui_type": "text",
        "bbox": list(bbox),
        "img_size": [1000, 1000],
    }


def radius_record(width, radius=None):
    """Score a tight pair and a loose triple; a wider image halves the Holo x values."""
    scale = width // 1000
    answers = sample_answers(*[(x // scale, y) for x, y in RADIUS_POINTS])
    example = radius_example()
    example["img_size"] = [width, 1000]
    example["bbox"] = [0, 0, width, 1000]
    return make_record(
        example,
        sample_answers((560 // scale, 100))[0],
        vote={
            "points": [holo_point_to_normalized(parse_answer(a)) for a in answers],
            "radius": radius,
        },
    )


def test_vote_radius_is_in_pixels_and_defaults_to_two_percent_of_the_width():
    pair_vote, triple_vote = [310.0, 100.0], [530.0, 100.0]

    assert radius_record(1000, radius=20)["vote_point"] == pair_vote
    assert radius_record(1000, radius=40)["vote_point"] == triple_vote
    assert radius_record(1000)["vote_point"] == pair_vote

    wide = radius_record(2000)

    assert wide["sample_points"] == radius_record(1000)["sample_points"]
    assert wide["vote_point"] == triple_vote


def test_vote_falls_back_to_the_greedy_answer_when_no_sample_parses():
    record = make_record(
        radius_example(),
        '{"x": 500, "y": 500}',
        vote={"points": [None, None, None], "radius": 20},
    )

    assert record["sample_points"] == [None, None, None]
    assert record["vote_point"] is None
    assert record["greedy_point"] == [500.0, 500.0]
    assert record["prediction_normalized"] == [0.5, 0.5]
    assert verdicts(record) == (True, True, False)


def test_score_examples_vote_scores_greedy_vote_and_medoid(tmp_path):
    sampler = FakeSampler()
    jsonl_path = tmp_path / "out.jsonl"

    records = score_examples(
        vote_examples(), greedy_engine, jsonl_path, batch_size=2, sampler=sampler
    )

    assert sampler.calls == [["click a", "click b"], ["click c", "click d"]]
    by_id = {record["id"]: record for record in records}

    assert list(by_id["a"]) == [
        "id",
        "img_filename",
        "instruction",
        "application",
        "group",
        "platform",
        "ui_type",
        "bbox_xyxy_pixels",
        "img_size_wh",
        "holo_point_0_1000",
        "prediction_normalized",
        "raw_answer",
        "correct",
    ] + list(VOTE_KEYS)
    a = by_id["a"]
    assert a["greedy_point"] == [790.0, 105.0]
    assert a["sample_points"] == [
        [350.0, 150.0],
        [800.0, 100.0],
        [352.0, 150.0],
        [348.0, 155.0],
    ]
    assert a["vote_point"] == [352.0, 150.0]
    assert a["prediction_normalized"] == [0.352, 0.3]
    assert verdicts(a) == (True, False, True)
    assert a["raw_answer"] == VOTE_GREEDY["click a"]
    assert a["holo_point_0_1000"] == [790, 210]

    b = by_id["b"]
    assert b["vote_point"] == [900.0, 400.0]
    assert verdicts(b) == (True, False, True)

    c = by_id["c"]
    assert c["sample_points"] == [[200.0, 100.0], [240.0, 100.0], [210.0, 100.0], None]
    assert c["vote_point"] == [200.0, 100.0]
    assert verdicts(c) == (False, False, True)

    d = by_id["d"]
    assert d["sample_points"] == [None] * 4
    assert d["vote_point"] is None
    assert d["greedy_point"] == [100.0, 50.0]
    assert d["prediction_normalized"] == [0.1, 0.1]
    assert verdicts(d) == (False, False, False)

    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    assert all(set(VOTE_KEYS) <= set(json.loads(line)) for line in lines)


def test_vote_mode_off_keeps_the_record_unchanged(tmp_path):
    jsonl_path = tmp_path / "out.jsonl"

    records = score_examples(vote_examples(), greedy_engine, jsonl_path, batch_size=2)

    assert all(not set(VOTE_KEYS) & set(record) for record in records)
    assert records[0] == {
        "id": "a",
        "img_filename": "a.png",
        "instruction": "click a",
        "application": "app",
        "group": "CAD",
        "platform": "macos",
        "ui_type": "text",
        "bbox_xyxy_pixels": [300, 100, 400, 200],
        "img_size_wh": [1000, 500],
        "holo_point_0_1000": [790, 210],
        "prediction_normalized": [0.79, 0.21],
        "raw_answer": VOTE_GREEDY["click a"],
        "correct": False,
    }


def test_score_examples_rejects_a_sampler_with_the_wrong_shape(tmp_path):
    with pytest.raises(RuntimeError, match="3 sample lists for 2 items"):
        score_examples(
            vote_examples()[:2],
            greedy_engine,
            tmp_path / "out.jsonl",
            batch_size=2,
            sampler=lambda batch: ["no point"] * 3,
        )


def test_vote_metrics_scores_each_rule_from_the_records(tmp_path):
    records = score_examples(
        vote_examples(),
        greedy_engine,
        tmp_path / "out.jsonl",
        batch_size=2,
        sampler=FakeSampler(),
    )

    vote = near_miss_metrics(records)
    rules = vote_metrics(records)

    assert (vote["accuracy_percent"], vote["item_count"]) == (50.0, 4)
    assert vote["median_miss_distance_px"] == pytest.approx(
        (5 + math.hypot(350, 150)) / 2
    )
    assert rules["greedy"]["accuracy_percent"] == 0.0
    assert rules["greedy"]["median_miss_distance_px"] == pytest.approx(
        (math.hypot(10, 180) + math.hypot(350, 150)) / 2
    )
    assert rules["medoid"] == {
        "correct": 3,
        "item_count": 4,
        "accuracy": 0.75,
        "accuracy_percent": 75.0,
    }


def fake_vllm_module(monkeypatch):
    """Replace vLLM with parameter recorders; no model or GPU is loaded."""
    requests = []
    vllm = types.ModuleType("vllm")
    vllm.sampling_params = types.ModuleType("vllm.sampling_params")
    vllm.LLM = lambda **options: "llm"

    def sampling_params(**options):
        requests.append(options)
        return SimpleNamespace(**options)

    vllm.SamplingParams = sampling_params
    vllm.sampling_params.StructuredOutputsParams = lambda **options: ("schema", options)
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", vllm.sampling_params)
    return requests


def test_sampled_request_asks_for_k_answers_with_the_greedy_schema(monkeypatch):
    fake_vllm_module(monkeypatch)

    llm, greedy = load_vllm_model("org/model", "abc123")
    sampled = load_sample_params(8, 0.7)

    schema = ("schema", {"json": GROUNDING_SCHEMA})
    assert llm == "llm"
    assert vars(greedy) == {
        "temperature": 0,
        "max_tokens": 128,
        "structured_outputs": schema,
    }
    assert vars(sampled) == {
        "n": 8,
        "temperature": 0.7,
        "top_p": 0.95,
        "max_tokens": 128,
        "structured_outputs": schema,
    }


def test_vllm_sampler_returns_every_sample_of_one_request(monkeypatch, tmp_path):
    path = gradient_image(tmp_path / "screen.png", (30, 18))
    monkeypatch.setattr(eval_screenspot_pro, "load_dataset_image", lambda example: path)

    class FakeVllm:
        def __init__(self, count):
            self.count = count

        def chat(self, conversations, sampling_params, **chat_kwargs):
            self.sampling_params = sampling_params
            self.chat_kwargs = chat_kwargs
            self.conversations = conversations
            return [
                SimpleNamespace(
                    outputs=[
                        SimpleNamespace(text=sample)
                        for sample in sample_answers(
                            *[(index, 0) for index in range(self.count)]
                        )
                    ]
                )
                for _ in conversations
            ]

    engine = FakeVllm(3)
    params = SimpleNamespace(n=3)
    one_item = ['{"x": 0, "y": 0}', '{"x": 1, "y": 0}', '{"x": 2, "y": 0}']

    answers = generate_samples_vllm(zoom_examples()[:2], engine, params, None)

    assert answers == [one_item, one_item]
    assert engine.sampling_params is params
    assert engine.chat_kwargs == {"chat_template_kwargs": {"enable_thinking": False}}
    assert [
        conversation[0]["content"][1]["text"] for conversation in engine.conversations
    ] == [build_prompt("click a"), build_prompt("click b")]
    with pytest.raises(RuntimeError, match="instead of 3"):
        generate_samples_vllm(zoom_examples()[:1], FakeVllm(2), params, None)


def test_main_samples_run_reports_greedy_vote_and_medoid(monkeypatch, tmp_path, capsys):
    sampler = FakeSampler()
    fake_runtime(monkeypatch, vote_examples(), greedy_engine, sampler=sampler)
    out = tmp_path / "vote" / "out"
    run = ["--samples", "4", "--temperature", "0.5", "--batch-size", "2"]

    assert eval_screenspot_pro.main([*run, "--out", str(out)]) == 0

    assert sampler.calls == [["click a", "click b"], ["click c", "click d"]]
    assert [vars(params) for params in sampler.params] == [
        {"n": 4, "temperature": 0.5}
    ] * 2
    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["accuracy_percent"] == 50.0
    assert summary["near_miss"]["accuracy_percent"] == 50.0
    assert summary["near_miss_pass1"] is None
    assert summary["vote"]["greedy"]["accuracy_percent"] == 0.0
    assert summary["vote"]["medoid"]["accuracy_percent"] == 75.0
    assert summary["samples"] == 4
    assert summary["sampling"] == {"n": 4, "temperature": 0.5, "top_p": 0.95}
    assert summary["vote_radius"] is None
    output = out.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
    assert all("correct_greedy" in json.loads(line) for line in output)
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith("SCREENSPOT_PRO accuracy=50.0% items=4 elapsed=")
    assert line.endswith("greedy_accuracy=0.0% medoid_accuracy=75.0%")
    assert "pass1_accuracy" not in line


def test_main_passes_the_vote_radius_to_the_records(monkeypatch, tmp_path):
    example = radius_example(bbox=[520, 90, 540, 110])
    fake_runtime(monkeypatch, [example], greedy_engine, sampler=FakeSampler())

    out = tmp_path / "radius" / "out"
    run = ["--samples", "5", "--vote-radius", "40"]
    assert eval_screenspot_pro.main([*run, "--out", str(out)]) == 0
    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert (summary["accuracy_percent"], summary["vote_radius"]) == (100.0, 40)

    out = tmp_path / "default" / "out"
    assert eval_screenspot_pro.main(["--samples", "5", "--out", str(out)]) == 0
    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert (summary["accuracy_percent"], summary["vote_radius"]) == (0.0, None)


def test_main_samples_run_resumes_records_with_the_same_settings(monkeypatch, tmp_path):
    sampler = FakeSampler()
    fake_runtime(monkeypatch, vote_examples(), greedy_engine, sampler=sampler)
    out = tmp_path / "resume" / "out"
    run = ["--samples", "4", "--batch-size", "2", "--out", str(out)]

    assert eval_screenspot_pro.main([*run, "--limit", "2"]) == 0
    assert eval_screenspot_pro.main(run) == 0

    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert (summary["item_count"], summary["accuracy_percent"]) == (4, 50.0)
    assert sampler.calls == [["click a", "click b"], ["click c", "click d"]]


def test_rescore_reports_greedy_vote_and_medoid_for_a_sampled_run(tmp_path, capsys):
    path = tmp_path / "out.jsonl"
    records = score_examples(
        vote_examples(), greedy_engine, path, batch_size=2, sampler=FakeSampler()
    )
    before = path.read_bytes()

    assert rescore.main([str(path)]) == 0

    assert path.read_bytes() == before
    line, block = capsys.readouterr().out.split("\n", 1)
    assert line.startswith("SCREENSPOT_PRO accuracy=50.0% items=4 hit_le_10px=75.0%")
    assert line.endswith("greedy_accuracy=0.0% medoid_accuracy=75.0%")
    assert "pass1_accuracy" not in line
    assert json.loads(block) == {
        "near_miss": near_miss_metrics(records),
        "refusal": refusal_metrics(records),
        "vote": vote_metrics(records),
    }


def test_main_samples_refuse_bad_settings_and_foreign_records(monkeypatch, tmp_path):
    fake_runtime(monkeypatch, vote_examples(), greedy_engine, sampler=FakeSampler())
    plain = tmp_path / "plain" / "out"
    short = tmp_path / "short" / "out"
    for out in (plain, short):
        out.with_suffix(".jsonl").parent.mkdir(parents=True)
    plain.with_suffix(".jsonl").write_text(
        json.dumps(make_record(vote_examples()[0], VOTE_GREEDY["click a"])) + "\n",
        encoding="utf-8",
    )
    short_record = make_record(
        vote_examples()[0],
        VOTE_GREEDY["click a"],
        vote={"points": [None, None], "radius": 20},
    )
    short.with_suffix(".jsonl").write_text(
        json.dumps(short_record) + "\n", encoding="utf-8"
    )

    with pytest.raises(SystemExit, match="vllm engine"):
        eval_screenspot_pro.main(["--samples", "4", "--engine", "transformers"])
    with pytest.raises(SystemExit, match="--zoom"):
        eval_screenspot_pro.main(["--samples", "4", "--zoom"])
    for out in (plain, short):
        with pytest.raises(SystemExit, match="other sample settings"):
            eval_screenspot_pro.main(["--samples", "4", "--out", str(out)])


def subset_fixture() -> list[dict]:
    examples = []
    for group, ui_type, count in (("A", "text", 60), ("A", "icon", 30), ("B", "text", 10)):
        for index in range(count):
            examples.append(
                {"id": f"{group}-{ui_type}-{index:03d}", "group": group, "ui_type": ui_type}
            )
    return examples


def test_stratified_subset_allocates_each_stratum_its_share():
    examples = subset_fixture()
    ids = stratified_subset(examples, 20, seed=0)
    assert len(ids) == len(set(ids)) == 20
    by_id = {example["id"]: example for example in examples}
    counts = {}
    for value in ids:
        key = (by_id[value]["group"], by_id[value]["ui_type"])
        counts[key] = counts.get(key, 0) + 1
    assert counts == {("A", "text"): 12, ("A", "icon"): 6, ("B", "text"): 2}


def test_stratified_subset_is_seeded_and_input_order_independent():
    examples = subset_fixture()
    picked = stratified_subset(examples, 20, seed=0)
    assert picked == stratified_subset(list(reversed(examples)), 20, seed=0)
    assert picked != stratified_subset(examples, 20, seed=1)
    every_id = sorted(example["id"] for example in examples)
    assert stratified_subset(examples, 100, seed=0) == every_id
    assert stratified_subset(examples, 500, seed=0) == every_id


def test_stratified_subset_breaks_remainder_ties_by_stratum_key():
    examples = [
        {"id": f"{group}{index:03d}", "group": group, "ui_type": "text"}
        for group in ("A", "B")
        for index in range(50)
    ]
    ids = stratified_subset(examples, 5, seed=0)
    assert sum(value.startswith("A") for value in ids) == 3
    assert sum(value.startswith("B") for value in ids) == 2


def test_load_subset_ids_reads_objects_and_bare_lists(tmp_path):
    path = tmp_path / "subset.json"
    path.write_text(json.dumps({"ids": [3, "a"]}), encoding="utf-8")
    assert load_subset_ids(path) == ["3", "a"]
    path.write_text(json.dumps(["x", 7]), encoding="utf-8")
    assert load_subset_ids(path) == ["x", "7"]


def test_subset_examples_keeps_the_subset_order_and_rejects_missing_ids():
    examples = [{"id": "1"}, {"id": "2"}, {"id": "3"}]
    assert subset_examples(examples, ["3", "1"]) == [{"id": "3"}, {"id": "1"}]
    with pytest.raises(RuntimeError, match="missing"):
        subset_examples(examples, ["1", "9"])


def test_parse_args_subset_defaults_to_the_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("HARNESS_SUBSET", raising=False)
    assert parse_args([]).subset is None
    monkeypatch.setenv("HARNESS_SUBSET", str(tmp_path / "subset.json"))
    assert parse_args([]).subset == tmp_path / "subset.json"
    assert parse_args(["--subset", "cli.json"]).subset == Path("cli.json")


def test_checked_in_sspro_400_subset():
    path = Path(__file__).parent / "subsets" / "sspro_400.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    ids = load_subset_ids(path)
    assert payload["seed"] == 0
    assert payload["size"] == 400
    assert payload["stratify"] == ["group", "ui_type"]
    assert len(ids) == len(set(ids)) == 400
    assert sum(payload["strata"].values()) == 400


def refusal_example(item_id="r1", present=False):
    return {
        "id": item_id,
        "img_filename": f"{item_id}.png",
        "instruction": f"click {item_id}",
        "application": "app",
        "group": "element_grounding" if present else "refusal_grounding",
        "platform": "desktop",
        "ui_type": "button",
        "bbox": [100, 100, 200, 200] if present else None,
        "img_size": [1000, 500],
        "target_present": present,
    }


def test_parse_answer_returns_the_not_found_marker():
    assert parse_answer('{"not_found": true}') == NOT_FOUND
    assert parse_answer('Result:\n```json\n{"not_found": true}\n```') == NOT_FOUND
    assert parse_answer('{"not_found": false}') is None
    assert parse_answer('{"not_found": "true"}') is None
    assert parse_answer('{"x": 500, "y": 250}') == (500, 250)
    assert holo_point_to_normalized(NOT_FOUND) is None


def test_build_prompt_refusal_mode_adds_the_not_found_option():
    assert build_prompt("click the button") == (
        "Localize an element on the GUI image according to the provided target "
        "and output a click position.\n"
        f" * You must output a valid JSON following the format: {GROUNDING_SCHEMA}\n"
        " Your target is:\nclick the button"
    )
    assert build_prompt("click the button", "refusal") == (
        "Localize an element on the GUI image according to the provided target "
        "and output a click position.\n"
        f" * You must output a valid JSON following the format: {REFUSAL_SCHEMA}\n"
        ' * If the target is not visible on the screen, output {"not_found": true} instead.\n'
        " Your target is:\nclick the button"
    )
    with pytest.raises(ValueError, match="prompt mode"):
        build_prompt("click the button", "other")


def test_refusal_schema_wraps_the_grounding_schema():
    assert REFUSAL_SCHEMA == {
        "anyOf": [
            GROUNDING_SCHEMA,
            {
                "properties": {
                    "not_found": {"const": True, "title": "Not Found", "type": "boolean"}
                },
                "required": ["not_found"],
                "title": "NotFound",
                "type": "object",
            },
        ]
    }


def test_parse_args_benchmark_and_prompt_mode(monkeypatch):
    monkeypatch.delenv("HARNESS_BENCHMARK", raising=False)
    monkeypatch.delenv("HARNESS_PROMPT_MODE", raising=False)

    args = parse_args([])

    assert args.benchmark == "screenspot_pro"
    assert args.prompt_mode == "plain"

    monkeypatch.setenv("HARNESS_BENCHMARK", "osworld_g")
    monkeypatch.setenv("HARNESS_PROMPT_MODE", "refusal")

    args = parse_args([])

    assert args.benchmark == "osworld_g"
    assert args.prompt_mode == "refusal"
    assert parse_args(["--benchmark", "venusbench_gd"]).benchmark == "venusbench_gd"
    assert parse_args(["--prompt-mode", "plain"]).prompt_mode == "plain"


def test_make_record_scores_absent_and_present_targets():
    absent = refusal_example()

    refused = make_record(absent, '{"not_found": true}')

    assert refused["correct"] is True
    assert refused["not_found"] is True
    assert refused["target_present"] is False
    assert refused["bbox_xyxy_pixels"] is None
    assert refused["holo_point_0_1000"] is None
    assert refused["prediction_normalized"] is None

    wrong_click = make_record(absent, '{"x": 500, "y": 500}')
    assert wrong_click["correct"] is False
    assert "not_found" not in wrong_click

    unparseable = make_record(absent, "no point")
    assert unparseable["correct"] is False

    present = refusal_example("p1", present=True)

    false_refusal = make_record(present, '{"not_found": true}')
    assert false_refusal["correct"] is False
    assert false_refusal["not_found"] is True
    assert "target_present" not in false_refusal

    hit = make_record(present, '{"x": 150, "y": 300}')
    assert hit["correct"] is True
    assert "not_found" not in hit
    assert "target_present" not in hit


def test_refusal_metrics_reports_all_blocks():
    records = [
        make_record(refusal_example("a", present=True), '{"x": 150, "y": 300}'),
        make_record(refusal_example("b", present=True), '{"not_found": true}'),
        make_record(refusal_example("c", present=True), "no point"),
        make_record(refusal_example("d"), '{"not_found": true}'),
        make_record(refusal_example("e"), '{"x": 10, "y": 10}'),
        make_record(refusal_example("f"), "garbage"),
    ]

    block = refusal_metrics(records)

    assert block["present"] == {
        "correct": 1,
        "item_count": 3,
        "accuracy": 1 / 3,
        "accuracy_percent": 33.3,
    }
    assert block["absent"] == {
        "correct": 1,
        "item_count": 3,
        "accuracy": 1 / 3,
        "accuracy_percent": 33.3,
    }
    assert block["false_refusal"] == {"count": 1, "rate": 1 / 3, "rate_percent": 33.3}
    assert block["unparseable"] == {"count": 2, "present": 1, "absent": 1}


def test_refusal_metrics_on_a_plain_run_has_no_absent_block():
    records = [make_record(refusal_example("a", present=True), "no point")]

    block = refusal_metrics(records)

    assert block["absent"] is None
    assert block["present"]["item_count"] == 1
    assert block["false_refusal"] == {"count": 0, "rate": 0.0, "rate_percent": 0.0}
    assert block["unparseable"] == {"count": 1, "present": 1, "absent": 0}


def test_category_accuracy_counts_each_entry_of_a_list_field():
    records = [
        {"group": ["text_matching", "refusal"], "correct": True},
        {"group": ["text_matching"], "correct": False},
        {"group": "CAD", "correct": True},
        {"correct": False},
    ]

    accuracy = category_accuracy(records, "group")

    assert accuracy["text_matching"]["item_count"] == 2
    assert accuracy["text_matching"]["accuracy_percent"] == 50.0
    assert accuracy["refusal"]["accuracy_percent"] == 100.0
    assert accuracy["CAD"]["accuracy_percent"] == 100.0
    assert accuracy["unknown"]["accuracy_percent"] == 0.0


def test_metrics_log_fields_adds_refusal_fields_only_on_a_signal():
    records = [
        make_record(refusal_example("a", present=True), '{"x": 150, "y": 300}'),
        make_record(refusal_example("b"), '{"not_found": true}'),
    ]
    block = refusal_metrics(records)

    fields = metrics_log_fields(near_miss_metrics(records), refusal=block)

    assert "refusal_accuracy=100.0%" in fields
    assert "false_refusal_rate=0.0%" in fields

    plain_records = [make_record(refusal_example("a", present=True), '{"x": 150, "y": 300}')]
    plain_block = refusal_metrics(plain_records)

    assert metrics_log_fields(
        near_miss_metrics(plain_records), refusal=plain_block
    ) == metrics_log_fields(near_miss_metrics(plain_records))

    unparseable_records = [
        make_record(refusal_example("a", present=True), "no point")
    ]
    fields = metrics_log_fields(
        near_miss_metrics(unparseable_records),
        refusal=refusal_metrics(unparseable_records),
    )
    assert fields.endswith("unparseable=1")


def test_zoom_fields_scores_absent_targets_by_the_final_answer():
    size = [1000, 500]

    refused_at_pass1 = zoom_fields(None, None, None, True, None, size)
    assert refused_at_pass1["correct"] is True

    clicked_then_refused = zoom_fields(
        (0.5, 0.5), [400, 200, 600, 300], '{"not_found": true}', False, None, size
    )
    assert clicked_then_refused["correct"] is True

    clicked_twice = zoom_fields(
        (0.5, 0.5), [400, 200, 600, 300], '{"x": 500, "y": 500}', False, None, size
    )
    assert clicked_twice["correct"] is False


def test_plain_mode_fixed_batch_records_are_unchanged(tmp_path):
    records = score_examples(
        vote_examples(), greedy_engine, tmp_path / "out.jsonl", batch_size=2
    )

    base = {
        "application": "app",
        "platform": "macos",
        "ui_type": "text",
        "img_size_wh": [1000, 500],
    }
    assert records == [
        dict(
            base,
            id=item_id,
            img_filename=f"{item_id}.png",
            instruction=f"click {item_id}",
            group="CAD" if item_id < "c" else "Dev",
            bbox_xyxy_pixels=VOTE_BBOX[item_id],
            holo_point_0_1000=[x, y],
            prediction_normalized=[x / 1000, y / 1000],
            raw_answer=VOTE_GREEDY[f"click {item_id}"],
            correct=False,
        )
        for item_id, (x, y) in {
            "a": (790, 210),
            "b": (880, 420),
            "c": (190, 200),
            "d": (100, 100),
        }.items()
    ]


def test_main_refusal_mode_uses_the_refusal_schema_and_scores_absent_targets(
    monkeypatch, tmp_path, capsys
):
    examples = [refusal_example("p1", present=True), refusal_example("r1")]
    captured = {}
    monkeypatch.setattr(
        eval_screenspot_pro,
        "require_supported_gpu",
        lambda: (SimpleNamespace(__version__="0.0"), "Fake GPU"),
    )
    monkeypatch.setattr(
        eval_screenspot_pro, "ensure_runtime_packages", lambda engine: None
    )
    monkeypatch.setattr(
        eval_screenspot_pro, "has_lora_adapter", lambda model_ref: False
    )
    monkeypatch.setattr(
        eval_screenspot_pro,
        "load_benchmark_examples",
        lambda benchmark, cache_dir, **kwargs: examples,
    )

    def fake_load_vllm(model, revision, schema):
        captured["schema"] = schema
        return object(), None

    def fake_generate(batch, model, params, max_pixels, prompt_mode, task):
        captured["prompt_mode"] = prompt_mode
        captured["task"] = task
        return [
            '{"x": 150, "y": 300}' if e["target_present"] else '{"not_found": true}'
            for e in batch
        ]

    monkeypatch.setattr(eval_screenspot_pro, "load_vllm_model", fake_load_vllm)
    monkeypatch.setattr(eval_screenspot_pro, "generate_batch_vllm", fake_generate)
    out = tmp_path / "refusal" / "out"

    assert (
        eval_screenspot_pro.main(
            ["--benchmark", "osworld_g", "--prompt-mode", "refusal", "--out", str(out)]
        )
        == 0
    )

    assert captured["schema"] == REFUSAL_SCHEMA
    assert captured["prompt_mode"] == "refusal"
    assert captured["task"] == "click"
    summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["benchmark"] == "OSWorld-G"
    assert summary["prompt_mode"] == "refusal"
    assert summary["accuracy_percent"] == 100.0
    assert summary["refusal"]["absent"]["accuracy_percent"] == 100.0
    assert summary["refusal"]["false_refusal"]["count"] == 0
    line = capsys.readouterr().out.splitlines()[-1]
    assert line.startswith("OSWORLD_G accuracy=100.0% items=2")
    assert "refusal_accuracy=100.0%" in line
    assert "false_refusal_rate=0.0%" in line


def test_rescore_reports_refusal_metrics(tmp_path, capsys):
    records = [
        make_record(refusal_example("a", present=True), '{"x": 150, "y": 300}'),
        make_record(refusal_example("b", present=True), '{"not_found": true}'),
        make_record(refusal_example("c"), '{"not_found": true}'),
    ]
    path = tmp_path / "out.jsonl"
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8"
    )

    assert rescore.main([str(path)]) == 0

    line, block = capsys.readouterr().out.split("\n", 1)
    assert "refusal_accuracy=100.0%" in line
    assert "false_refusal_rate=50.0%" in line
    metrics = json.loads(block)
    assert metrics["refusal"]["absent"]["accuracy_percent"] == 100.0
    assert metrics["refusal"]["false_refusal"]["count"] == 1
    assert metrics["refusal"]["unparseable"]["count"] == 0


def test_point_in_polygon_uses_the_official_ray_casting_rule():
    # A right triangle with the hypotenuse from (100, 0) to (0, 100).
    triangle = [0, 0, 100, 0, 0, 100]
    image_size = [100, 100]
    assert point_in_polygon((0.25, 0.25), triangle, image_size) is True
    assert point_in_polygon((0.8, 0.8), triangle, image_size) is False
    assert point_in_polygon((0.9, 0.05), triangle, image_size) is True
    assert point_in_polygon(None, triangle, image_size) is False
    assert point_in_polygon((0.25, 0.25), None, image_size) is False
    assert point_in_polygon((0.25, 0.25), [], image_size) is False

    # A concave arrow shape: the notch between the tips is outside.
    arrow = [0, 0, 100, 0, 100, 100, 50, 50, 0, 100]
    assert point_in_polygon((0.9, 0.5), arrow, image_size) is True
    assert point_in_polygon((0.5, 0.8), arrow, image_size) is False


def test_target_hit_prefers_the_polygon_over_the_box():
    bbox = [0, 0, 100, 100]
    triangle = [0, 0, 100, 0, 0, 100]
    image_size = [100, 100]
    inside_box_outside_polygon = (0.8, 0.8)
    assert hit_test(inside_box_outside_polygon, bbox, image_size) is True
    assert (
        target_hit(inside_box_outside_polygon, bbox, triangle, image_size) is False
    )
    assert target_hit(inside_box_outside_polygon, bbox, None, image_size) is True


def polygon_example():
    return {
        "id": "p1",
        "img_filename": "p.png",
        "instruction": "click the triangle",
        "application": "unknown",
        "group": ["element_recognition"],
        "platform": "desktop",
        "ui_type": ["Icon"],
        "bbox": [0.0, 0.0, 100.0, 100.0],
        "polygon": [0.0, 0.0, 100.0, 0.0, 0.0, 100.0],
        "img_size": [100, 100],
        "target_present": True,
        "benchmark": "osworld_g",
    }


def test_make_record_scores_polygon_rows_by_the_polygon():
    example = polygon_example()

    inside = make_record(example, '{"x": 250, "y": 250}')
    assert inside["correct"] is True
    assert inside["polygon"] == [0.0, 0.0, 100.0, 0.0, 0.0, 100.0]

    # Pixel (80, 80) is inside the bounding box but outside the triangle.
    outside = make_record(example, '{"x": 800, "y": 800}')
    assert outside["correct"] is False

    without_polygon = polygon_example()
    del without_polygon["polygon"]
    boxed = make_record(without_polygon, '{"x": 800, "y": 800}')
    assert boxed["correct"] is True
    assert "polygon" not in boxed


def test_parse_args_osworld_g_variants_default_to_the_standard_protocol(monkeypatch):
    monkeypatch.delenv("HARNESS_OSWORLD_G_INSTRUCTIONS", raising=False)
    monkeypatch.delenv("HARNESS_OSWORLD_G_HIT", raising=False)
    args = parse_args([])
    assert args.osworld_g_instructions == "original"
    assert args.osworld_g_hit == "polygon"
    monkeypatch.setenv("HARNESS_OSWORLD_G_INSTRUCTIONS", "refined")
    monkeypatch.setenv("HARNESS_OSWORLD_G_HIT", "bbox")
    args = parse_args([])
    assert args.osworld_g_instructions == "refined"
    assert args.osworld_g_hit == "bbox"
    args = parse_args(["--osworld-g-instructions", "original", "--osworld-g-hit", "polygon"])
    assert args.osworld_g_instructions == "original"
    assert args.osworld_g_hit == "polygon"
