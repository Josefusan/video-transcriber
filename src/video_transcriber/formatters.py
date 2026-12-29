from __future__ import annotations

import json
import math
import re
import unicodedata
from pathlib import Path

from .models import TranscriptResult, TranscriptSegment, _join_text_parts

_WORD_JOINER = "\u2060"
_NO_LINE_START = set(".,!?;:)]}\"”。，、！？；：」』）】》〉")
_NO_LINE_END = set("([{\"「『（【《〈")
_CJK_SENTENCE_END = set("。！？")
_CJK_CLAUSE_PUNCT = set("，、；：")
_ASCII_CLAUSE_PUNCT = set(",;:—–")
_ABBREVIATIONS = {
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "sr.",
    "jr.",
    "st.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "u.s.",
    "u.k.",
    "no.",
    "fig.",
    "vol.",
    "approx.",
}
_COMMON_EXTENSIONS = {
    "ai",
    "c",
    "com",
    "cpp",
    "css",
    "csv",
    "dev",
    "edu",
    "gif",
    "go",
    "gov",
    "gz",
    "h",
    "htm",
    "html",
    "io",
    "java",
    "jpeg",
    "jpg",
    "js",
    "json",
    "jsx",
    "m4a",
    "md",
    "mkv",
    "mov",
    "mp3",
    "mp4",
    "net",
    "org",
    "pdf",
    "php",
    "png",
    "py",
    "rb",
    "rs",
    "sh",
    "sql",
    "svg",
    "tar",
    "toml",
    "ts",
    "tsx",
    "txt",
    "wav",
    "webm",
    "webp",
    "xml",
    "yaml",
    "yml",
    "zip",
}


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


def format_vtt_timestamp(seconds: float) -> str:
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def _char_display_width(ch: str) -> int:
    if unicodedata.category(ch) in {"Mn", "Me", "Cf"}:
        return 0
    return 2 if unicodedata.east_asian_width(ch) in {"W", "F"} else 1


def _display_width(text: str) -> int:
    return sum(_char_display_width(ch) for ch in text)


def _is_wide_char(ch: str) -> bool:
    return unicodedata.east_asian_width(ch) in {"W", "F"}


def _escape_cue_text(text: str) -> str:
    """Escape SRT/WebVTT control sequences by inserting a zero-width word joiner."""
    text = text.replace("<", f"<{_WORD_JOINER}")
    text = text.replace("{", f"{{{_WORD_JOINER}")
    text = text.replace("-->", f"--{_WORD_JOINER}>")
    return text


def _ends_sentence(prev_text: str, next_text: str = "") -> bool:
    """Return True if prev_text ends a sentence, avoiding decimals, filenames, and abbreviations."""
    stripped = prev_text.rstrip().rstrip('"\'”’)]}」』）】')
    if not stripped:
        return False

    last = stripped[-1]
    if last in {"!", "?", "。", "！", "？"}:
        return True
    if last != ".":
        return False

    # Avoid breaking on ellipsis
    if stripped.endswith(".."):
        return False

    last_token = stripped.rsplit(None, 1)[-1].lstrip('("\'“‘[{「『（【')
    if last_token.lower() in _ABBREVIATIONS:
        return False
    # Single-letter initials like "J."
    if len(last_token) == 2 and last_token[0].isalpha():
        return False

    next_stripped = next_text.lstrip()
    next_first = next_stripped[:1]
    # Decimal split across segments, e.g. "3." + "5"
    if len(stripped) >= 2 and stripped[-2].isdigit() and next_first.isdigit():
        return False

    # Filename or domain extension split across segments, e.g. "index." + "php"
    if len(stripped) >= 2 and stripped[-2].isalnum() and next_stripped:
        match = re.match(r"^([A-Za-z0-9]+)\b", next_stripped)
        if match and match.group(1).lower() in _COMMON_EXTENSIONS:
            return False

    return True


def _find_split_candidates(text: str) -> list[tuple[int, int, int]]:
    """Find candidate split points as (left_end, right_start, priority)."""
    n = len(text)
    candidates: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int]] = set()

    def add(left_end: int, right_start: int, priority: int) -> None:
        if left_end <= 0 or right_start >= n:
            return
        key = (left_end, right_start)
        if key not in seen:
            seen.add(key)
            candidates.append((left_end, right_start, priority))

    i = 0
    while i < n:
        ch = text[i]
        if ch.isspace():
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            left_part = text[:i].rstrip()
            right_part = text[j:]
            if left_part and right_part:
                last_char = left_part[-1]
                if _ends_sentence(left_part, right_part):
                    prio = 4
                elif last_char in _ASCII_CLAUSE_PUNCT or last_char in _CJK_CLAUSE_PUNCT:
                    prio = 3
                else:
                    prio = 2
                add(i, j, prio)
            i = j
            continue

        if ch in _CJK_SENTENCE_END or ch in _CJK_CLAUSE_PUNCT:
            end_idx = i + 1
            while end_idx < n and text[end_idx] in {'"', "'", "”", "’", "」", "』", "）", "】", ")"}:
                end_idx += 1
            next_idx = end_idx
            while next_idx < n and text[next_idx].isspace():
                next_idx += 1
            if next_idx < n:
                prio = 4 if ch in _CJK_SENTENCE_END else 3
                add(end_idx, next_idx, prio)
            i = end_idx
            continue

        if i > 0 and not text[i - 1].isspace():
            prev_ch = text[i - 1]
            if (
                (_is_wide_char(prev_ch) or _is_wide_char(ch))
                and ch not in _NO_LINE_START
                and prev_ch not in _NO_LINE_END
            ):
                add(i, i, 1)

        i += 1

    return candidates


def _hard_split_at_cols(text: str, max_cols: int) -> tuple[str, str]:
    width = 0
    split_at = 0
    for idx, ch in enumerate(text):
        cw = _char_display_width(ch)
        if width + cw > max_cols and idx > 0:
            break
        width += cw
        split_at = idx + 1
    if split_at <= 0:
        split_at = 1
    return text[:split_at], text[split_at:].lstrip()


def _greedy_wrap_lines(text: str, max_cols: int) -> list[str]:
    remaining = re.sub(r"\s+", " ", text).strip()
    if not remaining:
        return []

    lines: list[str] = []
    while remaining:
        if _display_width(remaining) <= max_cols:
            lines.append(remaining)
            break

        candidates = _find_split_candidates(remaining)
        fitting: list[tuple[int, int, int, int]] = []
        for l_end, r_start, prio in candidates:
            left = remaining[:l_end].rstrip()
            if not left:
                continue
            lw = _display_width(left)
            if 0 < lw <= max_cols:
                fitting.append((l_end, r_start, prio, lw))

        if fitting:
            best = max(
                fitting,
                key=lambda item: (
                    1 if (item[3] >= max_cols * 0.65 and item[2] >= 3) else 0,
                    item[3],
                    item[2],
                ),
            )
            l_end, r_start, _, _ = best
            lines.append(remaining[:l_end].rstrip())
            remaining = remaining[r_start:].lstrip()
        else:
            left, remaining = _hard_split_at_cols(remaining, max_cols)
            lines.append(left)

    return lines


def _wrap_cue_lines(text: str, max_cols: int = 42, max_lines: int = 2) -> list[str]:
    """Wrap subtitle text into <= max_lines lines of <= max_cols CJK-aware display columns."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    total_w = _display_width(cleaned)
    if total_w <= max_cols or max_lines <= 1:
        return [cleaned]

    if max_lines == 2:
        candidates = _find_split_candidates(cleaned)
        best_pair: tuple[str, str] | None = None
        best_score = float("inf")
        for l_end, r_start, prio in candidates:
            left = cleaned[:l_end].rstrip()
            right = cleaned[r_start:].lstrip()
            if not left or not right:
                continue
            lw = _display_width(left)
            rw = _display_width(right)
            if lw <= max_cols and rw <= max_cols:
                score = abs(lw - rw) - prio * 3.5
                if score < best_score:
                    best_score = score
                    best_pair = (left, right)
        if best_pair is not None:
            return [best_pair[0], best_pair[1]]

    lines = _greedy_wrap_lines(cleaned, max_cols)
    if len(lines) <= max_lines:
        return lines

    head = lines[: max_lines - 1]
    tail = _join_text_parts(lines[max_lines - 1 :])
    return [*head, tail]


def _split_text_into_chunks(text: str, max_cols: int, max_lines: int, min_chunks: int) -> list[str]:
    max_cue_cols = max_cols * max_lines

    def needs_split(piece: str, target_parts: int) -> bool:
        if target_parts > 1:
            return True
        if _display_width(piece) > max_cue_cols:
            return True
        return len(_greedy_wrap_lines(piece, max_cols)) > max_lines

    def split_once(piece: str, target_parts: int) -> tuple[str, str] | None:
        total_w = _display_width(piece)
        target_left = min(max_cue_cols, max(1, total_w / max(2, target_parts)))
        candidates = _find_split_candidates(piece)
        if not candidates:
            if total_w > max_cue_cols:
                return _hard_split_at_cols(piece, max_cue_cols)
            return None

        best: tuple[str, str] | None = None
        best_score = float("inf")
        for l_end, r_start, prio in candidates:
            left = piece[:l_end].rstrip()
            right = piece[r_start:].lstrip()
            if not left or not right:
                continue
            lw = _display_width(left)
            if lw > max_cue_cols:
                continue
            # Prefer punctuation near target_left without creating tiny orphan chunks
            dist = abs(lw - target_left)
            score = dist - prio * 6.0
            if lw < 4 or _display_width(right) < 4:
                score += 20.0
            if score < best_score:
                best_score = score
                best = (left, right)

        if best is None and total_w > max_cue_cols:
            return _hard_split_at_cols(piece, max_cue_cols)
        return best

    chunks: list[str] = []
    remaining = text
    remaining_parts = max(1, min_chunks)

    while remaining:
        if not needs_split(remaining, remaining_parts):
            chunks.append(remaining)
            break

        # Recompute minimum chunks needed for the remaining text width
        rem_by_cols = max(1, math.ceil(_display_width(remaining) / max_cue_cols))
        parts_needed = max(remaining_parts, rem_by_cols, 2)
        split_result = split_once(remaining, parts_needed)
        if split_result is None:
            chunks.append(remaining)
            break

        left, right = split_result
        if not right:
            chunks.append(left)
            break
        chunks.append(left)
        remaining = right
        remaining_parts = max(1, parts_needed - 1)

    return chunks


def _split_segment_into_cues(
    seg: TranscriptSegment,
    *,
    max_duration: float = 7.0,
    max_cols: int = 42,
    max_lines: int = 2,
) -> list[TranscriptSegment]:
    """Split overly long (>7s or >84 cols) segments cleanly across timed cues."""
    text = re.sub(r"\s+", " ", seg.text).strip()
    if not text:
        return []

    start = seg.start
    end = max(seg.end, seg.start + 0.1)
    duration = end - start
    max_cue_cols = max_cols * max_lines

    by_duration = math.ceil(duration / max_duration) if duration > max_duration else 1
    by_cols = math.ceil(_display_width(text) / max_cue_cols) if _display_width(text) > max_cue_cols else 1
    min_chunks = max(by_duration, by_cols)

    if min_chunks <= 1 and len(_greedy_wrap_lines(text, max_cols)) <= max_lines:
        return [TranscriptSegment(start=start, end=end, text=text)]

    chunks = _split_text_into_chunks(text, max_cols, max_lines, min_chunks)
    if len(chunks) <= 1:
        return [TranscriptSegment(start=start, end=end, text=text)]

    weights = [max(1, _display_width(chunk)) for chunk in chunks]
    total_weight = sum(weights)

    cues: list[TranscriptSegment] = []
    cur_start = start
    for idx, (chunk, weight) in enumerate(zip(chunks, weights, strict=True)):
        if idx == len(chunks) - 1:
            cur_end = end
        else:
            cur_end = cur_start + duration * (weight / total_weight)
            cur_end = min(end, max(cur_end, cur_start + 0.05))
        cues.append(TranscriptSegment(start=cur_start, end=cur_end, text=chunk))
        cur_start = cur_end

    return cues


def _build_formatted_cues(segments: list[TranscriptSegment]) -> list[tuple[float, float, str]]:
    cues: list[tuple[float, float, str]] = []
    for seg in segments:
        for sub_seg in _split_segment_into_cues(seg):
            wrapped = _wrap_cue_lines(sub_seg.text, max_cols=42, max_lines=2)
            if not wrapped:
                continue
            body = "\n".join(_escape_cue_text(line) for line in wrapped)
            cues.append((sub_seg.start, max(sub_seg.end, sub_seg.start + 0.1), body))
    return cues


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
        prev_ends_sentence = bool(cur_parts) and _ends_sentence(cur_parts[-1], text)

        should_break = False
        if cur_parts:
            if gap > max_gap_seconds:
                should_break = True
            elif cur_len >= target_chars and (prev_ends_sentence or elapsed >= max_duration_seconds):
                should_break = True
            elif elapsed >= max_duration_seconds * 1.4:
                should_break = True

        if should_break:
            paragraphs.append((cur_start, _join_text_parts(cur_parts)))
            cur_start = seg.start
            cur_parts = [text]
            cur_len = len(text)
        else:
            cur_parts.append(text)
            cur_len += len(text) + 1

        cur_end = max(cur_end, seg.end)

    if cur_parts:
        paragraphs.append((cur_start, _join_text_parts(cur_parts)))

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
    for idx, (start_sec, end_sec, body) in enumerate(_build_formatted_cues(result.segments), start=1):
        start = format_srt_timestamp(start_sec)
        end = format_srt_timestamp(end_sec)
        blocks.append(f"{idx}\n{start} --> {end}\n{body}")
    return "\n\n".join(blocks).rstrip() + "\n"


def render_vtt(result: TranscriptResult) -> str:
    cues = _build_formatted_cues(result.segments)
    if not cues:
        return "WEBVTT\n"

    blocks = [
        f"{format_vtt_timestamp(start_sec)} --> {format_vtt_timestamp(end_sec)}\n{body}"
        for start_sec, end_sec, body in cues
    ]
    return "WEBVTT\n\n" + "\n\n".join(blocks).rstrip() + "\n"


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
        "vtt": ("transcript.vtt", render_vtt),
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
