"""The copied harness code and fake answers must match their sources."""

from sync_harness import (
    FAKE_ANSWERS,
    PROMPT_MODULE,
    extract_fake_answers,
    extract_prompt_module,
)


def test_prompt_module_matches_harness():
    assert PROMPT_MODULE.read_text(encoding="utf-8") == extract_prompt_module()


def test_fake_answers_match_fixture():
    assert FAKE_ANSWERS.read_text(encoding="utf-8") == extract_fake_answers()
