import pytest

from web_bot.asr.options import (
    ALLOWED_ASR_COMPUTE_TYPES,
    ALLOWED_ASR_MODELS,
    ALLOWED_ASR_SEGMENTATION_MODES,
    DEFAULT_VAD_SILENCE_MS,
    MAX_HOTWORDS_CHARS,
    MAX_VAD_SILENCE_MS,
    MIN_VAD_SILENCE_MS,
    AsrOptionError,
    normalize_asr_audio_enhance,
    normalize_asr_compute_type,
    normalize_asr_context_carry,
    normalize_asr_hotwords,
    normalize_asr_language,
    normalize_asr_model,
    normalize_asr_segmentation_mode,
    normalize_asr_vad_silence_ms,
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


@pytest.mark.parametrize("value", ["turbo", "large-v3", "medium", "small"])
def test_normalize_asr_model_accepts_allowed_values(value):
    assert value in ALLOWED_ASR_MODELS
    assert normalize_asr_model(value) == value
    assert normalize_asr_model() == "turbo"


@pytest.mark.parametrize("value", [None, "", "base", "TURBO", 1, True])
def test_invalid_model_has_stable_error(value):
    with pytest.raises(AsrOptionError) as caught:
        normalize_asr_model(value)
    assert caught.value.code == "invalid_model"


@pytest.mark.parametrize("value", ["float16", "int8_float16", "int8"])
def test_normalize_asr_compute_type_accepts_allowed_values(value):
    assert value in ALLOWED_ASR_COMPUTE_TYPES
    assert normalize_asr_compute_type(value) == value
    assert normalize_asr_compute_type() == "float16"


@pytest.mark.parametrize("value", [None, "", "float32", "FP16", 16, False])
def test_invalid_compute_type_has_stable_error(value):
    with pytest.raises(AsrOptionError) as caught:
        normalize_asr_compute_type(value)
    assert caught.value.code == "invalid_compute_type"


@pytest.mark.parametrize("value", ["vad", "fixed"])
def test_normalize_asr_segmentation_mode_accepts_allowed_values(value):
    assert value in ALLOWED_ASR_SEGMENTATION_MODES
    assert normalize_asr_segmentation_mode(value) == value
    assert normalize_asr_segmentation_mode() == "vad"


@pytest.mark.parametrize("value", [None, "", "VAD", "dynamic", 0, True])
def test_invalid_segmentation_mode_has_stable_error(value):
    with pytest.raises(AsrOptionError) as caught:
        normalize_asr_segmentation_mode(value)
    assert caught.value.code == "invalid_segmentation_mode"


def test_normalize_asr_hotwords_is_trimmed_and_bounded():
    assert normalize_asr_hotwords() == ""
    assert normalize_asr_hotwords("  皮皮酱 原神  ") == "皮皮酱 原神"
    assert len(normalize_asr_hotwords("热" * MAX_HOTWORDS_CHARS)) == MAX_HOTWORDS_CHARS
    for invalid in (None, 123, ["皮皮酱"], "热" * (MAX_HOTWORDS_CHARS + 1)):
        with pytest.raises(AsrOptionError) as caught:
            normalize_asr_hotwords(invalid)
        assert caught.value.code == "invalid_hotwords"


def test_normalize_asr_audio_enhance_accepts_bool_and_none():
    assert normalize_asr_audio_enhance() is True
    assert normalize_asr_audio_enhance(True) is True
    assert normalize_asr_audio_enhance(False) is False
    assert normalize_asr_audio_enhance(None) is True
    for invalid in ("true", "false", 1, 0, []):
        with pytest.raises(AsrOptionError) as caught:
            normalize_asr_audio_enhance(invalid)
        assert caught.value.code == "invalid_audio_enhance"


def test_normalize_asr_vad_silence_ms_bounds_and_type():
    assert normalize_asr_vad_silence_ms() == DEFAULT_VAD_SILENCE_MS == 600
    assert normalize_asr_vad_silence_ms(MIN_VAD_SILENCE_MS) == 250
    assert normalize_asr_vad_silence_ms(MAX_VAD_SILENCE_MS) == 2000
    for invalid in (249, 2001, True, False, "600", 600.0, None):
        with pytest.raises(AsrOptionError) as caught:
            normalize_asr_vad_silence_ms(invalid)
        assert caught.value.code == "invalid_vad_silence_ms"


def test_normalize_asr_context_carry_accepts_bool_and_none():
    assert normalize_asr_context_carry() is True
    assert normalize_asr_context_carry(True) is True
    assert normalize_asr_context_carry(False) is False
    assert normalize_asr_context_carry(None) is True
    for invalid in ("true", 1, 0, {}):
        with pytest.raises(AsrOptionError) as caught:
            normalize_asr_context_carry(invalid)
        assert caught.value.code == "invalid_context_carry"
