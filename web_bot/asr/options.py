ALLOWED_ASR_LANGUAGES = frozenset({"zh", "ja", "en", "auto"})
MAX_INITIAL_PROMPT_CHARS = 500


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


def whisper_language(value: str) -> str | None:
    language = normalize_asr_language(value)
    return None if language == "auto" else language
