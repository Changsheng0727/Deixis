import json
from pathlib import Path

from parity_harness import load_harness

PAGE = Path(__file__).parent / "webgpu-test" / "index.html"


def test_page_uses_the_exact_harness_prompt() -> None:
    hs = load_harness()
    html = PAGE.read_text(encoding="utf-8")

    # json.dumps output is a valid JS string literal; the page embeds it.
    assert json.dumps(hs.build_prompt("")) in html


def test_page_pins_transformers_js_and_reads_the_model_url_parameter() -> None:
    html = PAGE.read_text(encoding="utf-8")

    assert "@huggingface/transformers@4.3.2" in html
    assert 'get("model")' in html
    assert 'dtype: "q4f16"' in html
    assert 'device: "webgpu"' in html
    assert "enable_thinking: false" in html
