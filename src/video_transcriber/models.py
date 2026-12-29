from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3000 <= code <= 0x303F  # CJK Symbols and Punctuation
        or 0x3040 <= code <= 0x309F  # Hiragana
        or 0x30A0 <= code <= 0x30FF  # Katakana
        or 0x31F0 <= code <= 0x31FF  # Katakana Phonetic Extensions
        or 0x3400 <= code <= 0x4DBF  # CJK Unified Ideographs Extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
        or 0xFF01 <= code <= 0xFF60  # Fullwidth Forms
        or 0xFFE0 <= code <= 0xFFE6  # Fullwidth Signs
        or 0x20000 <= code <= 0x2A6DF  # CJK Unified Ideographs Extension B
    )


def _is_cjk_text(text: str) -> bool:
    """Return True when the text is predominantly Chinese/Japanese CJK characters."""
    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return False
    cjk_count = sum(1 for ch in chars if _is_cjk_char(ch))
    return (cjk_count / len(chars)) >= 0.3


def _join_text_parts(parts: list[str]) -> str:
    """Join text segments cleanly without inserting spurious spaces between CJK segments."""
    cleaned = [part.strip() for part in parts if part and part.strip()]
    if not cleaned:
        return ""
    if not _is_cjk_text("".join(cleaned)):
        return " ".join(cleaned)

    out = [cleaned[0]]
    for part in cleaned[1:]:
        prev = out[-1]
        if (
            prev[-1].isascii()
            and prev[-1].isalnum()
            and part[0].isascii()
            and part[0].isalnum()
        ):
            out.append(" ")
        out.append(part)
    return "".join(out)


@dataclass(slots=True)
class VideoMetadata:
    source: str
    title: str
    is_url: bool
    channel: str | None = None
    duration_seconds: float | None = None
    upload_date: str | None = None
    video_id: str | None = None
    extractor: str | None = None
    webpage_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class TranscriptSegment:
    start: float
    end: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
        }


@dataclass(slots=True)
class TranscriptResult:
    metadata: VideoMetadata
    segments: list[TranscriptSegment] = field(default_factory=list)
    method: str = ""
    language: str | None = None
    model: str | None = None

    @property
    def full_text(self) -> str:
        return _join_text_parts([seg.text for seg in self.segments])

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "method": self.method,
            "language": self.language,
            "model": self.model,
            "segment_count": len(self.segments),
            "segments": [seg.to_dict() for seg in self.segments],
        }
