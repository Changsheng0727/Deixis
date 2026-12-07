import pytest

from onnx import component_filename


def test_component_filename_matches_the_transformers_js_layout() -> None:
    assert component_filename("decoder", "q4f16") == "decoder_model_merged_q4f16.onnx"
    assert component_filename("embedding", "q4f16") == "embed_tokens_q4f16.onnx"
    assert component_filename("vision_encoder", "q4f16") == "vision_encoder_q4f16.onnx"
    assert component_filename("decoder", "fp16") == "decoder_model_merged_fp16.onnx"
    assert component_filename("embedding", "fp16") == "embed_tokens_fp16.onnx"
    assert component_filename("vision_encoder", "fp16") == "vision_encoder_fp16.onnx"


def test_component_filename_rejects_an_unknown_component() -> None:
    with pytest.raises(ValueError, match="Unknown component"):
        component_filename("mmproj", "fp16")
