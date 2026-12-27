from __future__ import annotations

import json
from pathlib import Path

from .models import TranscriptResult, TranscriptSegment


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_srt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def group_segments_into_paragraphs(
    segments: list[TranscriptSegment],
    *,
    max_gap_seconds: float = 2.5,
    target_chars: int = 600,
    max_duration_seconds: float = 45.0,
) -> list[tuple[float, str]]:
    """Group short segments into readable timestamped paragraphs."""
    if not segments:
        return []

    paragraphs: list[tuple[float, str]] = []
    cur_start = segments[0].start
    cur_end = segments[0].end
    cur_parts: list[str] = []
    cur_len = 0

    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue

        gap = seg.start - cur_end
        elapsed = seg.start - cur_start
        prev_ends_sentence = bool(cur_parts) and cur_parts[-1][-1:] in {".", "!", "?"}

        should_break = False
        if cur_parts:
            if gap > max_gap_seconds:
                should_break = True
            elif cur_len >= target_chars and (prev_ends_sentence or elapsed >= max_duration_seconds):
                should_break = True
            elif elapsed >= max_duration_seconds * 1.4:
                should_break = True

        if should_break:
            paragraphs.append((cur_start, " ".join(cur_parts)))
            cur_start = seg.start
            cur_parts = [text]
            cur_len = len(text)
        else:
            cur_parts.append(text)
            cur_len += len(text) + 1

        cur_end = max(cur_end, seg.end)

    if cur_parts:
        paragraphs.append((cur_start, " ".join(cur_parts)))

    return paragraphs


def render_markdown(result: TranscriptResult) -> str:
    meta = result.metadata
    lines = [f"# {meta.title}", ""]

    if meta.webpage_url:
        lines.append(f"- **Source:** {meta.webpage_url}")
    else:
        lines.append(f"- **Source:** `{meta.source}`")
    if meta.channel:
        lines.append(f"- **Channel:** {meta.channel}")
    if meta.upload_date:
        lines.append(f"- **Upload Date:** {meta.upload_date}")
    if meta.duration_seconds is not None:
        lines.append(f"- **Duration:** {format_timestamp(meta.duration_seconds)}")
    method_label = f"{result.method} ({result.model})" if result.model else result.method
    lines.append(f"- **Method:** {method_label}")
    if result.language:
        lines.append(f"- **Language:** {result.language}")

    lines.extend(["", "---", "", "## Transcript", ""])

    for start_ts, paragraph in group_segments_into_paragraphs(result.segments):
        lines.append(f"**[{format_timestamp(start_ts)}]** {paragraph}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_text(result: TranscriptResult) -> str:
    paragraphs = [p for _, p in group_segments_into_paragraphs(result.segments)]
    return "\n\n".join(paragraphs).rstrip() + "\n"


def render_srt(result: TranscriptResult) -> str:
    blocks: list[str] = []
    for idx, seg in enumerate(result.segments, start=1):
        start = format_srt_timestamp(seg.start)
        end = format_srt_timestamp(max(seg.end, seg.start + 0.1))
        blocks.append(f"{idx}\n{start} --> {end}\n{seg.text.strip()}")
    return "\n\n".join(blocks).rstrip() + "\n"


def render_json(result: TranscriptResult) -> str:
    return json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n"


def write_outputs(
    result: TranscriptResult,
    out_dir: Path,
    formats: list[str],
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    renderers = {
        "md": ("transcript.md", render_markdown),
        "txt": ("transcript.txt", render_text),
        "srt": ("transcript.srt", render_srt),
        "json": ("transcript.json", render_json),
    }

    for fmt in formats:
        if fmt not in renderers:
            raise ValueError(f"Unsupported output format: {fmt}")
        filename, fn = renderers[fmt]
        target = out_dir / filename
        target.write_text(fn(result), encoding="utf-8")
        written[fmt] = target

    return written
