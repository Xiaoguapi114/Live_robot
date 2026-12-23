ALLOWED_ASR_LANGUAGES = frozenset({"zh", "ja", "en", "auto"})
ALLOWED_ASR_MODELS = frozenset({"turbo", "large-v3", "medium", "small"})
ALLOWED_ASR_COMPUTE_TYPES = frozenset({"float16", "int8_float16", "int8"})
ALLOWED_ASR_SEGMENTATION_MODES = frozenset({"vad", "fixed"})
MAX_INITIAL_PROMPT_CHARS = 500
MAX_HOTWORDS_CHARS = 500
MIN_VAD_SILENCE_MS = 250
MAX_VAD_SILENCE_MS = 2000
DEFAULT_VAD_SILENCE_MS = 600


class AsrOptionError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def normalize_asr_language(value: object = "zh") -> str:
    if not isinstance(value, str) or value not in ALLOWED_ASR_LANGUAGES:
        raise AsrOptionError("invalid_language", "ASR language is invalid")
    return value


def normalize_initial_prompt(value: object = "") -> str:
    if not isinstance(value, str):
        raise AsrOptionError("invalid_initial_prompt", "ASR initial prompt is invalid")
    prompt = value.strip()
    if len(prompt) > MAX_INITIAL_PROMPT_CHARS:
        raise AsrOptionError("invalid_initial_prompt", "ASR initial prompt is too long")
    return prompt


def normalize_asr_model(value: object = "turbo") -> str:
    if not isinstance(value, str) or value not in ALLOWED_ASR_MODELS:
        raise AsrOptionError("invalid_model", "ASR model is invalid")
    return value


def normalize_asr_compute_type(value: object = "float16") -> str:
    if not isinstance(value, str) or value not in ALLOWED_ASR_COMPUTE_TYPES:
        raise AsrOptionError("invalid_compute_type", "ASR compute type is invalid")
    return value


def normalize_asr_segmentation_mode(value: object = "vad") -> str:
    if not isinstance(value, str) or value not in ALLOWED_ASR_SEGMENTATION_MODES:
        raise AsrOptionError(
            "invalid_segmentation_mode", "ASR segmentation mode is invalid"
        )
    return value


def normalize_asr_hotwords(value: object = "") -> str:
    if not isinstance(value, str):
        raise AsrOptionError("invalid_hotwords", "ASR hotwords is invalid")
    hotwords = value.strip()
    if len(hotwords) > MAX_HOTWORDS_CHARS:
        raise AsrOptionError("invalid_hotwords", "ASR hotwords is too long")
    return hotwords


def normalize_asr_audio_enhance(value: object = True) -> bool:
    if value is None:
        return True
    if not isinstance(value, bool):
        raise AsrOptionError("invalid_audio_enhance", "ASR audio enhance is invalid")
    return value


def normalize_asr_vad_silence_ms(value: object = DEFAULT_VAD_SILENCE_MS) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < MIN_VAD_SILENCE_MS
        or value > MAX_VAD_SILENCE_MS
    ):
        raise AsrOptionError(
            "invalid_vad_silence_ms", "ASR VAD silence duration is invalid"
        )
    return value


def normalize_asr_context_carry(value: object = True) -> bool:
    if value is None:
        return True
    if not isinstance(value, bool):
        raise AsrOptionError("invalid_context_carry", "ASR context carry is invalid")
    return value


def whisper_language(value: str) -> str | None:
    language = normalize_asr_language(value)
    return None if language == "auto" else language
