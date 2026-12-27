from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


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
        return " ".join(seg.text.strip() for seg in self.segments if seg.text.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "method": self.method,
            "language": self.language,
            "model": self.model,
            "segment_count": len(self.segments),
            "segments": [seg.to_dict() for seg in self.segments],
        }
