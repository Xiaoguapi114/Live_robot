"""PCM window assembly and overlap-aware transcript handling."""


PCM_SAMPLE_RATE = 16000
PCM_SAMPLE_WIDTH = 2
WINDOW_SECONDS = 6.0
OVERLAP_SECONDS = 1.0

_TERMINAL_PUNCTUATION = str.maketrans({"。": ".", "！": "!", "？": "?"})


class PcmWindowAssembler:
    """Emit fixed PCM windows with a fixed overlap."""

    def __init__(self):
        self._buffer = b""
        self._next_start_ms = 0

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        """Append PCM data and return every newly complete window."""
        self._buffer += data
        windows = []
        window_bytes = int(PCM_SAMPLE_RATE * PCM_SAMPLE_WIDTH * WINDOW_SECONDS)
        advance_bytes = int(
            PCM_SAMPLE_RATE * PCM_SAMPLE_WIDTH * (WINDOW_SECONDS - OVERLAP_SECONDS)
        )

        while len(self._buffer) >= window_bytes:
            windows.append((self._next_start_ms, self._buffer[:window_bytes]))
            self._buffer = self._buffer[advance_bytes:]
            self._next_start_ms += int((WINDOW_SECONDS - OVERLAP_SECONDS) * 1000)

        return windows


def _normalized_characters(text: str) -> tuple[str, list[int]]:
    characters = []
    positions = []
    for index, character in enumerate(text):
        if character.isspace():
            continue
        characters.append(character.translate(_TERMINAL_PUNCTUATION))
        positions.append(index)
    return "".join(characters), positions


def deduplicate_text(previous: str, current: str, min_overlap_chars: int = 2) -> str:
    """Remove the longest meaningful normalized suffix/prefix overlap."""
    emitted = current.strip()
    normalized_previous, _ = _normalized_characters(previous)
    normalized_current, current_positions = _normalized_characters(emitted)
    maximum_overlap = min(len(normalized_previous), len(normalized_current))

    for overlap in range(maximum_overlap, min_overlap_chars - 1, -1):
        if normalized_previous[-overlap:] == normalized_current[:overlap]:
            return emitted[current_positions[overlap - 1] + 1 :].strip()

    return emitted


class TranscriptAccumulator:
    """Assign IDs and discard overlap repeated by consecutive ASR windows."""

    def __init__(self):
        self._previous_text = ""
        self._next_id = 1

    def consume(self, text: str, start_ms: int, end_ms: int, created_at: str) -> dict | None:
        """Return one new transcript item, or ``None`` for no new text."""
        emitted = deduplicate_text(self._previous_text, text)
        if not emitted:
            return None

        item = {
            "id": self._next_id,
            "text": emitted,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "created_at": created_at,
        }
        self._previous_text = text.strip()
        self._next_id += 1
        return item
