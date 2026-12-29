from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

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
ProgressFn = Callable[[dict[str, Any]], None]
SegmentFn = Callable[[TranscriptSegment], None]


class TranscriptionCancelled(RuntimeError):
    """Raised when a transcription job is cancelled by the caller."""


# Keep the most recently loaded Faster-Whisper model warm in memory so repeat
# runs skip multi-second disk/GPU weight loading.
_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE_KEY: tuple[str, str, str] | None = None
_MODEL_CACHE_INSTANCE: Any = None


def detect_best_device() -> tuple[str, str]:
    """Detect the fastest supported CTranslate2 device and compute type."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass

    try:
        import ctranslate2

        mps_types = ctranslate2.get_supported_compute_types("mps")
        # Only auto-select MPS when true FP16 Metal acceleration is available;
        # otherwise cpu/int8 with BatchedInferencePipeline is faster and safer.
        if "float16" in mps_types:
            return "mps", "float16"
    except Exception:
        pass

    return "cpu", "int8"


def _resolve_device_and_compute(device: str, compute_type: str) -> tuple[str, str]:
    if device == "auto":
        resolved_device, default_compute = detect_best_device()
    else:
        resolved_device = device
        if resolved_device == "mps":
            try:
                import ctranslate2

                mps_types = ctranslate2.get_supported_compute_types("mps")
                default_compute = "float16" if "float16" in mps_types else "float32"
            except Exception:
                default_compute = "float32"
        else:
            default_compute = "int8" if resolved_device == "cpu" else "float16"

    resolved_compute = default_compute if compute_type == "auto" else compute_type
    if resolved_device == "mps" and resolved_compute == "int8":
        resolved_compute = default_compute
    return resolved_device, resolved_compute


def _get_whisper_model(
    model_size: str,
    device: str,
    compute_type: str,
    *,
    log: LogFn | None = None,
) -> tuple[Any, str, str]:
    global _MODEL_CACHE_KEY, _MODEL_CACHE_INSTANCE
    from faster_whisper import WhisperModel

    resolved_device, resolved_compute = _resolve_device_and_compute(device, compute_type)
    cpu_threads = max(1, os.cpu_count() or 4)
    key = (model_size, resolved_device, resolved_compute)

    with _MODEL_CACHE_LOCK:
        if _MODEL_CACHE_KEY == key and _MODEL_CACHE_INSTANCE is not None:
            if log:
                log(f"Using cached Faster-Whisper model '{model_size}' ({resolved_device}/{resolved_compute}).")
            return _MODEL_CACHE_INSTANCE, resolved_device, resolved_compute

    if log:
        log(f"Loading Faster-Whisper model '{model_size}' ({resolved_device}/{resolved_compute})...")

    try:
        model = WhisperModel(
            model_size,
            device=resolved_device,
            compute_type=resolved_compute,
            cpu_threads=cpu_threads,
        )
    except Exception as exc:
        if device == "auto" and resolved_device != "cpu":
            if log:
                log(f"Hardware device '{resolved_device}' unavailable ({exc}); falling back to cpu/int8.")
            resolved_device, resolved_compute = "cpu", "int8"
            key = (model_size, resolved_device, resolved_compute)
            model = WhisperModel(
                model_size,
                device=resolved_device,
                compute_type=resolved_compute,
                cpu_threads=cpu_threads,
            )
        else:
            raise

    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE_KEY = key
        _MODEL_CACHE_INSTANCE = model

    return model, resolved_device, resolved_compute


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
    beam_size: int = 2,
    batch_size: int = 8,
    log: LogFn | None = None,
    on_progress: ProgressFn | None = None,
    on_segment: SegmentFn | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[TranscriptSegment], str | None, float | None]:
    from faster_whisper import BatchedInferencePipeline

    if cancel_event and cancel_event.is_set():
        raise TranscriptionCancelled("Transcription cancelled.")

    model, resolved_device, resolved_compute = _get_whisper_model(
        model_size,
        device,
        compute_type,
        log=log,
    )

    if cancel_event and cancel_event.is_set():
        raise TranscriptionCancelled("Transcription cancelled.")

    audio = _decode_audio_ffmpeg(audio_path)
    audio_duration = len(audio) / 16000.0 if len(audio) > 0 else 0.0

    use_batched = batch_size > 1 and audio_duration >= 15.0
    t_start = time.perf_counter()

    if use_batched:
        pipeline = BatchedInferencePipeline(model=model)
        raw_segments, info = pipeline.transcribe(
            audio,
            language=language,
            batch_size=batch_size,
            beam_size=beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
        )
    else:
        raw_segments, info = model.transcribe(
            audio,
            language=language,
            beam_size=beam_size,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
        )

    detected_lang = getattr(info, "language", language)
    duration = float(getattr(info, "duration", None) or audio_duration or 0.0)
    if log:
        dur_str = f" ({duration / 60:.1f} min)" if duration else ""
        mode_tag = f"batched×{batch_size}" if use_batched else "sequential"
        log(
            f"Transcribing audio{dur_str} [language={detected_lang}, "
            f"{resolved_device}/{resolved_compute}, {mode_tag}, beam={beam_size}]..."
        )

    segments: list[TranscriptSegment] = []
    last_log_pct = -5
    last_log_time = t_start

    for raw_seg in raw_segments:
        if cancel_event and cancel_event.is_set():
            raise TranscriptionCancelled("Transcription cancelled.")

        text = re.sub(r"\s+", " ", raw_seg.text).strip()
        if not text:
            continue

        seg = TranscriptSegment(start=float(raw_seg.start), end=float(raw_seg.end), text=text)
        segments.append(seg)
        if on_segment:
            on_segment(seg)

        now = time.perf_counter()
        elapsed = max(0.05, now - t_start)
        if duration > 0:
            pct = min(99, max(1, int((seg.end / duration) * 100)))
            speed_x = seg.end / elapsed if seg.end > 0 else 0.0
            remaining_audio = max(0.0, duration - seg.end)
            eta_seconds = (remaining_audio / speed_x) if speed_x > 0.05 else None

            if on_progress:
                on_progress(
                    {
                        "percent": pct,
                        "elapsed_seconds": round(elapsed, 1),
                        "eta_seconds": round(eta_seconds, 1) if eta_seconds is not None else None,
                        "speed_x": round(speed_x, 1),
                        "segment_count": len(segments),
                    }
                )

            if log and (pct >= last_log_pct + 5 or (now - last_log_time) >= 4.0):
                last_log_pct = pct
                last_log_time = now
                eta_str = f", ETA ~{int(eta_seconds)}s" if eta_seconds is not None else ""
                log(f"  Whisper progress: {pct}% ({speed_x:.1f}x realtime{eta_str})")

    total_elapsed = max(0.05, time.perf_counter() - t_start)
    if log and duration > 0:
        log(f"  Whisper progress: 100% ({duration / total_elapsed:.1f}x realtime, {total_elapsed:.1f}s)")

    return segments, detected_lang, duration if duration > 0 else None


def transcribe_video(
    source: str,
    *,
    mode: str = "auto",
    model_size: str = "base",
    language: str | None = None,
    allow_auto_captions: bool = True,
    device: str = "auto",
    compute_type: str = "auto",
    beam_size: int = 2,
    batch_size: int = 8,
    keep_audio_dir: Path | None = None,
    log: LogFn | None = None,
    on_progress: ProgressFn | None = None,
    on_segment: SegmentFn | None = None,
    cancel_event: threading.Event | None = None,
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

    if cancel_event and cancel_event.is_set():
        raise TranscriptionCancelled("Transcription cancelled.")

    logger = log or (lambda msg: print(msg, file=sys.stderr))
    logger(f"Inspecting source: {source}")
    metadata: VideoMetadata = get_video_metadata(source)
    logger(f"Title: {metadata.title}")
    if metadata.duration_seconds:
        mins, secs = divmod(int(metadata.duration_seconds), 60)
        logger(f"Duration: {mins}m {secs:02d}s")

    if cancel_event and cancel_event.is_set():
        raise TranscriptionCancelled("Transcription cancelled.")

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

    if cancel_event and cancel_event.is_set():
        raise TranscriptionCancelled("Transcription cancelled.")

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
            batch_size=batch_size,
            log=logger,
            on_progress=on_progress,
            on_segment=on_segment,
            cancel_event=cancel_event,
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
