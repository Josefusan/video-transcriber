from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi

from .models import TranscriptResult, TranscriptSegment, VideoMetadata
from .sources import (
    extract_youtube_id,
    get_video_metadata,
    is_direct_media_url,
    prepare_audio,
)

LogFn = Callable[[str], None]


def _clean_caption_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fetch_youtube_transcript(
    video_id: str,
    languages: list[str] | None = None,
    allow_auto: bool = True,
) -> tuple[list[TranscriptSegment], str, str]:
    """Fetch transcript directly from YouTube.

    Returns (segments, method_label, language_code).
    """
    api = YouTubeTranscriptApi()
    transcript_list = api.list(video_id)
    preferred = languages or ["en", "en-US", "en-GB"]

    selected = None
    method = "youtube-manual-captions"

    try:
        selected = transcript_list.find_manually_created_transcript(preferred)
    except Exception:
        selected = None

    if selected is None and allow_auto:
        try:
            selected = transcript_list.find_generated_transcript(preferred)
            method = "youtube-auto-captions"
        except Exception:
            selected = None

    if selected is None:
        # Fall back to any available transcript (manual first, then generated)
        available = list(transcript_list)
        manual = [t for t in available if not t.is_generated]
        generated = [t for t in available if t.is_generated]
        if manual:
            selected = manual[0]
            method = "youtube-manual-captions"
        elif allow_auto and generated:
            selected = generated[0]
            method = "youtube-auto-captions"

    if selected is None:
        raise RuntimeError(f"No suitable YouTube captions found for video {video_id}.")

    fetched = selected.fetch()
    segments: list[TranscriptSegment] = []
    for item in fetched:
        text = _clean_caption_text(item.text)
        if not text:
            continue
        start = float(item.start)
        end = start + float(item.duration)
        segments.append(TranscriptSegment(start=start, end=end, text=text))

    return segments, method, selected.language_code


def _parse_timestamp_to_seconds(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    return float(ts)


def _parse_vtt_or_srt(path: Path) -> list[TranscriptSegment]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", raw)
    time_re = re.compile(
        r"(\d{1,2}:\d{2}:\d{2}[.,]\d{3}|\d{2}:\d{2}[.,]\d{3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[.,]\d{3}|\d{2}:\d{2}[.,]\d{3})"
    )

    segments: list[TranscriptSegment] = []
    prev_text = ""
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        ts_idx = next((i for i, line in enumerate(lines) if time_re.search(line)), None)
        if ts_idx is None:
            continue
        match = time_re.search(lines[ts_idx])
        if not match:
            continue
        start = _parse_timestamp_to_seconds(match.group(1))
        end = _parse_timestamp_to_seconds(match.group(2))
        text_lines = lines[ts_idx + 1 :]
        text = _clean_caption_text(" ".join(text_lines))
        if not text or text == prev_text:
            continue
        # Remove rolling-caption prefix duplication common in WebVTT
        if prev_text and text.startswith(prev_text):
            trimmed = text[len(prev_text) :].strip()
            if not trimmed:
                continue
            text = trimmed
        prev_text = text
        segments.append(TranscriptSegment(start=start, end=end, text=text))

    return segments


def fetch_ytdlp_subtitles(
    url: str,
    languages: list[str] | None,
    allow_auto: bool,
    work_dir: Path,
) -> tuple[list[TranscriptSegment], str, str | None]:
    sub_dir = work_dir / "subs"
    sub_dir.mkdir(parents=True, exist_ok=True)
    langs = languages or ["en", "en-US", "en-GB"]

    ydl_opts = {
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": allow_auto,
        "subtitleslangs": langs,
        "subtitlesformat": "vtt/srt/best",
        "outtmpl": str(sub_dir / "sub.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    sub_files = sorted(
        p for p in sub_dir.iterdir() if p.suffix.lower() in {".vtt", ".srt"}
    )
    if not sub_files:
        raise RuntimeError("No downloadable subtitles found via yt-dlp.")

    chosen = sub_files[0]
    parts = chosen.name.split(".")
    lang = parts[-2] if len(parts) >= 3 else None
    segments = _parse_vtt_or_srt(chosen)
    if not segments:
        raise RuntimeError(f"Subtitle file {chosen.name} contained no usable text.")
    return segments, "yt-dlp-subtitles", lang


def _decode_audio_ffmpeg(audio_path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode any audio/video file to a 16kHz mono float32 numpy array via ffmpeg."""
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-threads",
            "0",
            "-i",
            str(audio_path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def transcribe_with_whisper(
    audio_path: Path,
    model_size: str = "base",
    language: str | None = None,
    device: str = "auto",
    compute_type: str = "auto",
    beam_size: int = 5,
    log: LogFn | None = None,
) -> tuple[list[TranscriptSegment], str | None, float | None]:
    from faster_whisper import WhisperModel

    if device == "auto":
        device = "cpu"
    if compute_type == "auto":
        compute_type = "int8" if device == "cpu" else "float16"

    if log:
        log(f"Loading Faster-Whisper model '{model_size}' ({device}/{compute_type})...")

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    audio = _decode_audio_ffmpeg(audio_path)
    raw_segments, info = model.transcribe(
        audio,
        language=language,
        beam_size=beam_size,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    detected_lang = getattr(info, "language", language)
    duration = getattr(info, "duration", None)
    if log:
        dur_str = f" ({duration / 60:.1f} min)" if duration else ""
        log(f"Transcribing audio{dur_str} [language={detected_lang}]...")

    segments: list[TranscriptSegment] = []
    last_reported_pct = -10
    for seg in raw_segments:
        text = re.sub(r"\s+", " ", seg.text).strip()
        if not text:
            continue
        segments.append(
            TranscriptSegment(start=float(seg.start), end=float(seg.end), text=text)
        )
        if log and duration and duration > 0:
            pct = int((seg.end / duration) * 100)
            if pct >= last_reported_pct + 10:
                last_reported_pct = (pct // 10) * 10
                log(f"  Whisper progress: {min(last_reported_pct, 100)}%")

    return segments, detected_lang, float(duration) if duration is not None else None


def transcribe_video(
    source: str,
    *,
    mode: str = "auto",
    model_size: str = "base",
    language: str | None = None,
    allow_auto_captions: bool = True,
    device: str = "auto",
    compute_type: str = "auto",
    beam_size: int = 5,
    keep_audio_dir: Path | None = None,
    log: LogFn | None = None,
) -> TranscriptResult:
    """Transcribe any video URL or local media file.

    Modes:
      - 'auto': Prefer manual captions; if unavailable, use auto captions (when
        allow_auto_captions=True); otherwise download/extract audio and run Whisper.
      - 'captions': Only fetch existing captions/subtitles.
      - 'whisper': Always download/extract audio and transcribe locally with Faster-Whisper.
    """
    if mode not in {"auto", "captions", "whisper"}:
        raise ValueError(f"Unsupported mode: {mode}")

    logger = log or (lambda msg: print(msg, file=sys.stderr))
    logger(f"Inspecting source: {source}")
    metadata: VideoMetadata = get_video_metadata(source)
    logger(f"Title: {metadata.title}")
    if metadata.duration_seconds:
        mins, secs = divmod(int(metadata.duration_seconds), 60)
        logger(f"Duration: {mins}m {secs:02d}s")

    langs = [language] if language else None

    if mode in {"auto", "captions"} and metadata.is_url:
        yt_id = extract_youtube_id(source) or (
            metadata.video_id
            if (metadata.extractor or "").lower().startswith("youtube")
            else None
        )
        if yt_id:
            try:
                logger(f"Checking YouTube captions for {yt_id}...")
                segments, method, lang = fetch_youtube_transcript(
                    yt_id,
                    languages=langs,
                    allow_auto=allow_auto_captions,
                )
                logger(f"Fetched {len(segments)} caption segments via {method} [{lang}].")
                return TranscriptResult(
                    metadata=metadata,
                    segments=segments,
                    method=method,
                    language=lang,
                    model=None,
                )
            except Exception as exc:
                if mode == "captions":
                    raise RuntimeError(f"Failed to fetch YouTube captions: {exc}") from exc
                logger(f"YouTube captions unavailable ({exc}); falling back to Whisper.")
        elif is_direct_media_url(source):
            if mode == "captions":
                raise RuntimeError("Captions mode is not supported for direct media file URLs.")
            logger("Direct media URL detected; proceeding directly to Whisper transcription.")
        else:
            with tempfile.TemporaryDirectory(prefix="vt-subs-") as tmp:
                try:
                    logger("Checking site subtitles via yt-dlp...")
                    segments, method, lang = fetch_ytdlp_subtitles(
                        source,
                        languages=langs,
                        allow_auto=allow_auto_captions,
                        work_dir=Path(tmp),
                    )
                    logger(f"Fetched {len(segments)} subtitle segments via {method}.")
                    return TranscriptResult(
                        metadata=metadata,
                        segments=segments,
                        method=method,
                        language=lang,
                        model=None,
                    )
                except Exception as exc:
                    if mode == "captions":
                        raise RuntimeError(f"Failed to fetch subtitles: {exc}") from exc
                    logger(f"Subtitles unavailable ({exc}); falling back to Whisper.")

    if mode == "captions" and not metadata.is_url:
        raise RuntimeError("Captions mode is only supported for video URLs.")

    temp_dir = Path(tempfile.mkdtemp(prefix="vt-audio-"))
    try:
        work_dir = keep_audio_dir if keep_audio_dir else temp_dir
        logger("Downloading/extracting audio...")
        audio_path = prepare_audio(source, work_dir)
        logger(f"Audio ready: {audio_path}")

        segments, detected_lang, whisper_duration = transcribe_with_whisper(
            audio_path,
            model_size=model_size,
            language=language,
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
            log=logger,
        )
        if metadata.duration_seconds is None and whisper_duration is not None:
            metadata.duration_seconds = whisper_duration
        logger(f"Whisper transcription complete ({len(segments)} segments).")
        return TranscriptResult(
            metadata=metadata,
            segments=segments,
            method="faster-whisper",
            language=detected_lang,
            model=model_size,
        )
    finally:
        if not keep_audio_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
