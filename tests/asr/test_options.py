import pytest

from web_bot.asr.options import (
    AsrOptionError,
    normalize_asr_language,
    normalize_initial_prompt,
    whisper_language,
)


@pytest.mark.parametrize("value", ["zh", "ja", "en", "auto"])
def test_normalize_asr_language_accepts_only_public_values(value):
    assert normalize_asr_language(value) == value


def test_language_defaults_to_chinese_and_auto_maps_to_detection():
    assert normalize_asr_language() == "zh"
    assert whisper_language("auto") is None
    assert whisper_language("ja") == "ja"


@pytest.mark.parametrize("value", [None, "ZH", "fr", "", 1, True])
def test_invalid_language_has_stable_error(value):
    with pytest.raises(AsrOptionError) as caught:
        normalize_asr_language(value)
    assert caught.value.code == "invalid_language"


def test_initial_prompt_is_trimmed_and_bounded():
    assert normalize_initial_prompt("  主播名：皮皮酱  ") == "主播名：皮皮酱"
    assert normalize_initial_prompt() == ""
    with pytest.raises(AsrOptionError) as caught:
        normalize_initial_prompt("字" * 501)
    assert caught.value.code == "invalid_initial_prompt"
