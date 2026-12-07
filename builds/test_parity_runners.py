import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import parity_bf16
from parity_harness import load_harness, score_record
from parity_llamacpp import build_chat_request, extract_answer
from parity_onnx import (
    cap_processor_pixels,
    cast_feeds,
    graph_filename,
    greedy_generate,
    initial_cache_feeds,
    load_sessions,
    parse_variants,
    peak_rss_mb,
    update_cache,
)

HOLO_TEXT_CONFIG = {
    "hidden_size": 1024,
    "head_dim": 256,
    "num_key_value_heads": 2,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_value_head_dim": 128,
    "linear_num_value_heads": 16,
    "linear_conv_kernel_dim": 4,
}
HOLO_CONFIG = {"text_config": HOLO_TEXT_CONFIG}
CONV_DIM = 128 * 16 * 2 + 128 * 16  # 6144


def decoder_types() -> dict[str, str]:
    types_by_name = {
        "inputs_embeds": "tensor(float16)",
        "attention_mask": "tensor(int64)",
        "position_ids": "tensor(int64)",
    }
    for index in (0, 1):
        types_by_name[f"past_key_values.{index}.conv_state"] = "tensor(float16)"
        types_by_name[f"past_key_values.{index}.recurrent_state"] = "tensor(float)"
    for index in (2, 3):
        types_by_name[f"past_key_values.{index}.key"] = "tensor(float16)"
        types_by_name[f"past_key_values.{index}.value"] = "tensor(float16)"
    return types_by_name


def test_build_chat_request_mirrors_the_harness() -> None:
    hs = load_harness()
    prompt = hs.build_prompt("open the settings")

    request = build_chat_request(prompt, "aGVsbG8=", hs.GROUNDING_SCHEMA, 128)

    assert request["temperature"] == 0
    assert request["max_tokens"] == 128
    content = request["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image_url", "text"]
    assert content[0]["image_url"]["url"] == "data:image/png;base64,aGVsbG8="
    assert content[1]["text"] == prompt
    schema = request["response_format"]["json_schema"]["schema"]
    assert schema == hs.GROUNDING_SCHEMA
    assert request["chat_template_kwargs"] == {"enable_thinking": False}


def test_extract_answer_reads_the_first_choice() -> None:
    response = {"choices": [{"message": {"content": '{"x": 1, "y": 2}'}}]}

    assert extract_answer(response) == '{"x": 1, "y": 2}'


def test_score_record_uses_the_harness_rule() -> None:
    hs = load_harness()
    example = {
        "id": "item-1",
        "img_filename": "a.png",
        "bbox": [100, 100, 200, 200],
        "img_size": [1000, 1000],
    }

    hit = score_record(hs, example, '{"x": 150, "y": 150}')
    miss = score_record(hs, example, '{"x": 900, "y": 900}')
    refusal = score_record(hs, example, "no json here")

    assert hit["correct"] is True
    assert hit["prediction_normalized"] == [0.15, 0.15]
    assert miss["correct"] is False
    assert refusal["correct"] is False
    assert refusal["prediction_normalized"] is None


def test_initial_cache_feeds_shapes_and_dtypes() -> None:
    feeds = initial_cache_feeds(HOLO_CONFIG, decoder_types())

    assert feeds["past_key_values.0.conv_state"].shape == (1, CONV_DIM, 3)
    assert feeds["past_key_values.0.conv_state"].dtype == np.float16
    assert feeds["past_key_values.0.recurrent_state"].shape == (1, 16, 128, 128)
    assert feeds["past_key_values.0.recurrent_state"].dtype == np.float32
    assert feeds["past_key_values.2.key"].shape == (1, 2, 0, 256)
    assert feeds["past_key_values.3.value"].shape == (1, 2, 0, 256)


def test_update_cache_carries_present_into_past() -> None:
    types_by_name = decoder_types()
    feeds = initial_cache_feeds(HOLO_CONFIG, types_by_name)
    outputs = {
        "logits": np.zeros((1, 1, 8), dtype=np.float16),
        "present.0.conv_state": np.ones((1, CONV_DIM, 3), dtype=np.float16),
        "present.0.recurrent_state": np.ones((1, 16, 128, 128), dtype=np.float32),
        "present.2.key": np.ones((1, 2, 1, 256), dtype=np.float16),
        "present.2.value": np.ones((1, 2, 1, 256), dtype=np.float16),
    }

    update_cache(feeds, outputs, types_by_name)

    assert feeds["past_key_values.0.conv_state"].sum() == CONV_DIM * 3
    assert feeds["past_key_values.2.key"].shape == (1, 2, 1, 256)
    assert "present.0.conv_state" not in feeds


def test_cast_feeds_casts_and_rejects_missing() -> None:
    types_by_name = {"a": "tensor(float16)", "b": "tensor(int64)"}

    feeds = cast_feeds(types_by_name, {"a": [1.0], "b": [2], "extra": [0]})

    assert feeds["a"].dtype == np.float16
    assert feeds["b"].dtype == np.int64
    assert "extra" not in feeds
    with pytest.raises(ValueError, match="Missing feeds"):
        cast_feeds(types_by_name, {"a": [1.0]})


def test_cap_processor_pixels_sets_longest_edge() -> None:
    processor = types.SimpleNamespace(
        image_processor=types.SimpleNamespace(
            size={"shortest_edge": 65536, "longest_edge": 16777216}
        )
    )

    cap_processor_pixels(processor, 2073600)

    assert processor.image_processor.size == {
        "shortest_edge": 65536,
        "longest_edge": 2073600,
    }


def test_cap_processor_pixels_validates_and_noops() -> None:
    processor = types.SimpleNamespace(
        image_processor=types.SimpleNamespace(size={"shortest_edge": 65536})
    )

    with pytest.raises(ValueError, match="at least 65536"):
        cap_processor_pixels(processor, 1000)
    with pytest.raises(RuntimeError, match="image size limits"):
        cap_processor_pixels(types.SimpleNamespace(), 2073600)

    cap_processor_pixels(types.SimpleNamespace(), None)  # no processor needed


def test_graph_filename_matches_the_export_layout() -> None:
    assert graph_filename("decoder", "q4f16") == "decoder_model_merged_q4f16.onnx"
    assert graph_filename("embedding", "fp16") == "embed_tokens_fp16.onnx"
    assert graph_filename("vision_encoder", "fp32") == "vision_encoder_fp32.onnx"
    with pytest.raises(ValueError, match="Unknown component"):
        graph_filename("mmproj", "q4f16")
    with pytest.raises(ValueError, match="Unknown variant"):
        graph_filename("decoder", "int8")


def test_parse_variants_defaults_to_q4f16() -> None:
    assert parse_variants([]) == {
        "decoder": "q4f16",
        "embedding": "q4f16",
        "vision_encoder": "q4f16",
    }


def test_parse_variants_overrides_single_components() -> None:
    variants = parse_variants(["vision_encoder=fp16", "embedding=fp32"])

    assert variants == {
        "decoder": "q4f16",
        "embedding": "fp32",
        "vision_encoder": "fp16",
    }


def test_parse_variants_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="COMPONENT=VARIANT"):
        parse_variants(["fp16"])
    with pytest.raises(ValueError, match="Unknown component"):
        parse_variants(["mmproj=fp16"])
    with pytest.raises(ValueError, match="Unknown variant"):
        parse_variants(["decoder=int8"])


def test_load_sessions_fails_clearly_when_a_graph_is_missing(tmp_path: Path) -> None:
    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    (onnx_dir / "decoder_model_merged_q4f16.onnx").touch()
    (onnx_dir / "embed_tokens_q4f16.onnx").touch()
    variants = {"decoder": "q4f16", "embedding": "q4f16", "vision_encoder": "fp16"}

    with pytest.raises(SystemExit, match="vision_encoder=fp16") as excinfo:
        load_sessions(tmp_path, variants)

    assert "vision_encoder_fp16.onnx" in str(excinfo.value)


def test_parity_bf16_args_default_to_the_matrix_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "parity_bf16.py",
            "--model-repo",
            "m",
            "--revision",
            "r",
            "--subset",
            "s.json",
            "--out",
            "o.jsonl",
        ],
    )

    args = parity_bf16.parse_args()

    assert args.max_pixels == 2073600
    assert args.count == 20
    assert args.max_new_tokens == 128


def test_peak_rss_mb_is_positive() -> None:
    assert peak_rss_mb() > 0


def test_greedy_generate_prefills_decodes_and_stops_on_eos() -> None:
    calls: list[tuple[int, int, list[int]]] = []
    script = iter([11, 12, 7])  # last prefill step argues 11, then 12, then eos 7
    vocab = 20

    def decode_step(embeds: np.ndarray, position_ids: np.ndarray, past_len: int) -> np.ndarray:
        calls.append((past_len, embeds.shape[1], position_ids[0, 0].tolist()))
        token = next(script) if past_len >= 1 else 0
        logits = np.full((1, embeds.shape[1], vocab), -1.0, dtype=np.float32)
        logits[0, -1, token] = 1.0
        return logits

    def embed_token(token_id: int) -> np.ndarray:
        return np.full((1, 1, 4), token_id, dtype=np.float16)

    prompt_embeds = np.zeros((1, 2, 4), dtype=np.float16)
    prompt_positions = np.arange(6, dtype=np.int64).reshape(3, 1, 2)

    generated = greedy_generate(
        decode_step, embed_token, prompt_embeds, prompt_positions, 5, {7}, 8
    )

    assert generated == [11, 12]
    # Prefill: one call per prompt token, past grows 0 then 1.
    assert [call[0] for call in calls] == [0, 1, 2, 3]
    # Decode positions: seq_len + step + rope_delta on all three MRoPE dims.
    assert calls[2][2] == [2 + 0 + 5]
    assert calls[3][2] == [2 + 1 + 5]


def test_greedy_generate_respects_max_new_tokens() -> None:
    def decode_step(embeds: np.ndarray, position_ids: np.ndarray, past_len: int) -> np.ndarray:
        logits = np.zeros((1, embeds.shape[1], 4), dtype=np.float32)
        logits[0, -1, 1] = 1.0
        return logits

    generated = greedy_generate(
        decode_step,
        lambda token_id: np.zeros((1, 1, 2), dtype=np.float16),
        np.zeros((1, 1, 2), dtype=np.float16),
        np.zeros((3, 1, 1), dtype=np.int64),
        0,
        set(),
        3,
    )

    assert generated == [1, 1, 1]
