from __future__ import annotations

import base64
import concurrent.futures
import gc
import html
import inspect
import json
import math
import mimetypes
import os
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi

from .context_dev import (
    has_context_dev_key,
    scrape_webpage_or_pdf,
    scrape_youtube_transcript,
)
from .models import TranscriptResult, TranscriptSegment, VideoMetadata
from .ocr import extract_text_from_image
from .sources import (
    extract_youtube_id,
    get_video_metadata,
    is_direct_media_url,
    is_image_source,
    is_instagram_url,
    is_pdf_url,
    is_tiktok_url,
    is_twitter_url,
    is_url,
    normalize_instagram_url,
    normalize_twitter_url,
    prepare_audio,
)

LogFn = Callable[[str], None]
ProgressFn = Callable[[dict[str, Any]], None]
SegmentFn = Callable[[TranscriptSegment], None]


class TranscriptionCancelled(RuntimeError):
    """Raised when a transcription job is cancelled by the caller."""


_WHISPER_PHANTOM_PHRASES = {
    "amara.org",
    "bye",
    "bye bye",
    "goodbye",
    "like and subscribe",
    "mbc news",
    "please subscribe",
    "subscribe",
    "subtitles by the amara.org community",
    "thank you",
    "thank you for listening",
    "thank you for watching",
    "thanks for listening",
    "thanks for watching",
    "you",
}


def _detect_cpu_threads() -> int:
    """Return optimal CPU thread count (P-cores only on Apple Silicon macOS)."""
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                capture_output=True,
                text=True,
                check=True,
                timeout=2.0,
            )
            p_cores = int(proc.stdout.strip())
            if p_cores > 0:
                return p_cores
        except Exception:
            pass
    return max(1, os.cpu_count() or 4)


class ModelCache:
    """Thread-safe single-entry model cache with idle eviction (Vein-style linger)."""

    def __init__(self, idle_ttl_seconds: float = 300.0) -> None:
        self._idle_ttl_seconds = idle_ttl_seconds
        self._lock = threading.Lock()
        self._key: tuple[str, str, str] | None = None
        self._model: Any = None
        self._timer: threading.Timer | None = None
        self._generation = 0

    @property
    def idle_ttl_seconds(self) -> float:
        return self._idle_ttl_seconds

    @property
    def current_key(self) -> tuple[str, str, str] | None:
        with self._lock:
            return self._key

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    def _arm_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._model is None or self._idle_ttl_seconds <= 0:
            return
        expected_gen = self._generation
        timer = threading.Timer(
            self._idle_ttl_seconds,
            self._evict_if_idle,
            args=(expected_gen,),
        )
        timer.daemon = True
        timer.start()
        self._timer = timer

    def _evict_if_idle(self, expected_gen: int) -> None:
        old_model = None
        with self._lock:
            if self._generation != expected_gen:
                return
            old_model = self._model
            self._key = None
            self._model = None
            self._timer = None
        if old_model is not None:
            del old_model
            gc.collect()

    def get(self, key: tuple[str, str, str]) -> Any | None:
        with self._lock:
            if self._key == key and self._model is not None:
                self._generation += 1
                self._arm_timer_locked()
                return self._model
            return None

    def set(self, key: tuple[str, str, str], model: Any) -> None:
        old_model = None
        with self._lock:
            if self._model is not None and self._model is not model:
                old_model = self._model
            self._key = key
            self._model = model
            self._generation += 1
            self._arm_timer_locked()
        if old_model is not None:
            del old_model
            gc.collect()

    def touch(self) -> None:
        with self._lock:
            if self._model is not None:
                self._generation += 1
                self._arm_timer_locked()

    def clear(self) -> bool:
        old_model = None
        with self._lock:
            self._generation += 1
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            old_model = self._model
            self._key = None
            self._model = None
        if old_model is not None:
            del old_model
            gc.collect()
            return True
        return False


# Keep the most recently loaded Faster-Whisper model warm in memory for 5 minutes
# so repeat runs skip multi-second weight loading while idle memory is reclaimed.
_MODEL_CACHE = ModelCache(idle_ttl_seconds=300.0)


def clear_model_cache() -> bool:
    """Evict any cached Faster-Whisper model weights and collect garbage."""
    return _MODEL_CACHE.clear()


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
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Local Faster-Whisper is not installed in this serverless environment. "
            "Use YouTube URLs in Auto/Captions mode here, or run the local/Docker studio for Whisper."
        ) from exc

    resolved_device, resolved_compute = _resolve_device_and_compute(device, compute_type)
    cpu_threads = _detect_cpu_threads()
    key = (model_size, resolved_device, resolved_compute)

    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        if log:
            log(f"Using cached Faster-Whisper model '{model_size}' ({resolved_device}/{resolved_compute}).")
        return cached, resolved_device, resolved_compute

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
            cached_fallback = _MODEL_CACHE.get(key)
            if cached_fallback is not None:
                return cached_fallback, resolved_device, resolved_compute
            model = WhisperModel(
                model_size,
                device=resolved_device,
                compute_type=resolved_compute,
                cpu_threads=cpu_threads,
            )
        else:
            raise

    _MODEL_CACHE.set(key, model)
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


def _terminate_process(proc: subprocess.Popen[bytes]) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=2.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            pass


def _decode_audio_ffmpeg(
    audio_path: Path,
    sample_rate: int = 16000,
    cancel_event: threading.Event | None = None,
) -> Any:
    """Decode any audio/video file to a 16kHz mono float32 numpy array via cancelable ffmpeg."""
    import numpy as np

    if cancel_event and cancel_event.is_set():
        raise TranscriptionCancelled("Transcription cancelled.")

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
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
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    try:
        use_selector = False
        if proc.stdout is not None and proc.stderr is not None:
            try:
                out_fd = proc.stdout.fileno()
                err_fd = proc.stderr.fileno()
                use_selector = isinstance(out_fd, int) and isinstance(err_fd, int)
            except Exception:
                use_selector = False

        if use_selector and proc.stdout is not None and proc.stderr is not None:
            sel = selectors.DefaultSelector()
            try:
                sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
                sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")
                while sel.get_map():
                    if cancel_event and cancel_event.is_set():
                        _terminate_process(proc)
                        raise TranscriptionCancelled("Transcription cancelled.")
                    for key, _mask in sel.select(timeout=0.1):
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            sel.unregister(key.fileobj)
                        elif key.data == "stdout":
                            stdout_chunks.append(chunk)
                        else:
                            stderr_chunks.append(chunk)
            finally:
                sel.close()
        else:
            if proc.stdout is not None:
                while True:
                    if cancel_event and cancel_event.is_set():
                        _terminate_process(proc)
                        raise TranscriptionCancelled("Transcription cancelled.")
                    chunk = proc.stdout.read(65536)
                    if not chunk:
                        break
                    stdout_chunks.append(chunk)
            if proc.stderr is not None:
                err_data = proc.stderr.read()
                if err_data:
                    stderr_chunks.append(err_data)

        while proc.poll() is None:
            if cancel_event and cancel_event.is_set():
                _terminate_process(proc)
                raise TranscriptionCancelled("Transcription cancelled.")
            time.sleep(0.05)

        if cancel_event and cancel_event.is_set():
            raise TranscriptionCancelled("Transcription cancelled.")

        if proc.returncode != 0:
            raise subprocess.CalledProcessError(
                proc.returncode,
                cmd,
                output=b"".join(stdout_chunks),
                stderr=b"".join(stderr_chunks),
            )
    except TranscriptionCancelled:
        _terminate_process(proc)
        raise
    finally:
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    raw = b"".join(stdout_chunks)
    usable = len(raw) - (len(raw) % 4)
    if usable <= 0:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(raw[:usable], dtype=np.float32)


def _filter_supported_kwargs(fn: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter keyword arguments to those accepted by fn's signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _filter_quiet_hallucinations(
    audio: Any,
    segments: list[TranscriptSegment],
    sample_rate: int = 16000,
) -> list[TranscriptSegment]:
    """Drop isolated Whisper hallucination segments that sit on quiet/silent audio."""
    import numpy as np

    if not segments or audio.size == 0:
        return list(segments)

    frame_len = max(1, int(sample_rate * 0.05))
    n_frames = len(audio) // frame_len
    if n_frames == 0:
        if audio.size < 2:
            return list(segments)
        frames = audio.astype(np.float64, copy=False).reshape(1, -1)
        n_frames = 1
        frame_len = audio.size
    else:
        frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len).astype(
            np.float64, copy=False
        )

    diffs = np.diff(frames, axis=1)
    height = np.mean(diffs * diffs, axis=1) if diffs.size > 0 else np.zeros(n_frames, dtype=np.float64)
    powers = np.mean(frames * frames, axis=1)

    nz_h = height[height > 0]
    nz_p = powers[powers > 0]
    floor_h = float(np.percentile(nz_h, 10)) if nz_h.size > 0 else 0.0
    floor_p = float(np.percentile(nz_p, 10)) if nz_p.size > 0 else 0.0

    thresh_h = max(floor_h * 2.0, 1e-9)
    thresh_p = max(floor_p * 10.0, 1e-9)
    audio_duration = len(audio) / float(sample_rate)

    kept: list[TranscriptSegment] = []
    for idx, seg in enumerate(segments):
        s_idx = max(0, min(n_frames - 1, int(seg.start * sample_rate // frame_len)))
        e_idx = max(s_idx + 1, min(n_frames, int(math.ceil(seg.end * sample_rate / frame_len))))

        seg_h = float(np.mean(height[s_idx:e_idx]))
        seg_p = float(np.mean(powers[s_idx:e_idx]))

        norm_text = re.sub(r"[^\w\s.]", "", seg.text.lower()).strip().strip(".")
        if norm_text in _WHISPER_PHANTOM_PHRASES and seg_h <= 1e-9 and seg_p <= 1e-9:
            continue

        gap_before = seg.start if idx == 0 else (seg.start - segments[idx - 1].end)
        gap_after = (
            (audio_duration - seg.end)
            if idx == len(segments) - 1
            else (segments[idx + 1].start - seg.end)
        )
        seg_dur = max(0.0, seg.end - seg.start)

        if (
            seg_dur <= 6.0
            and gap_before >= 1.0
            and gap_after >= 1.0
            and seg_h <= thresh_h
            and seg_p <= thresh_p
        ):
            continue

        kept.append(seg)

    return kept


def detect_cloud_stt_provider() -> str | None:
    """Return configured cloud STT provider ('groq', 'openai', or 'gemini') when set."""
    if (os.environ.get("GROQ_API_KEY") or "").strip():
        return "groq"
    if (os.environ.get("OPENAI_API_KEY") or "").strip():
        return "openai"
    if (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip():
        return "gemini"
    return None


def _has_local_whisper() -> bool:
    if not shutil.which("ffmpeg"):
        return False
    try:
        import faster_whisper  # noqa: F401
        import numpy  # noqa: F401

        return True
    except ImportError:
        return False


def _transcribe_with_cloud_stt(
    audio_path: Path,
    *,
    language: str | None = None,
    initial_prompt: str | None = None,
    log: LogFn | None = None,
) -> tuple[list[TranscriptSegment], str | None, float | None, str]:
    """Serverless-friendly cloud speech-to-text (Groq Whisper, OpenAI Whisper, or Gemini)."""
    provider = detect_cloud_stt_provider()
    if provider is None:
        raise RuntimeError(
            "Speech-to-text for Instagram Reels / non-captioned videos on Vercel requires a cloud Whisper key. "
            "Add GROQ_API_KEY (free tier, whisper-large-v3-turbo), OPENAI_API_KEY, or GEMINI_API_KEY "
            "to your Vercel project environment variables—or run locally at http://127.0.0.1:8420/."
        )

    mime, _ = mimetypes.guess_type(str(audio_path))
    mime = mime or "audio/mp4"

    if provider in {"groq", "openai"}:
        if provider == "groq":
            api_key = os.environ["GROQ_API_KEY"].strip()
            endpoint = "https://api.groq.com/openai/v1/audio/transcriptions"
            model_name = os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
        else:
            api_key = os.environ["OPENAI_API_KEY"].strip()
            endpoint = "https://api.openai.com/v1/audio/transcriptions"
            model_name = os.environ.get("OPENAI_WHISPER_MODEL", "whisper-1")

        if log:
            log(f"Transcribing audio via {provider.title()} Whisper ({model_name})...")

        form_data: dict[str, Any] = {
            "model": model_name,
            "response_format": "verbose_json",
        }
        if language:
            form_data["language"] = language
        if initial_prompt:
            form_data["prompt"] = initial_prompt

        with audio_path.open("rb") as fh:
            resp = requests.post(
                endpoint,
                headers={"Authorization": f"Bearer {api_key}"},
                data=form_data,
                files={"file": (audio_path.name, fh, mime)},
                timeout=120,
            )
        if not resp.ok:
            raise RuntimeError(
                f"{provider.title()} Whisper API error ({resp.status_code}): {resp.text[:300]}"
            )
        payload = resp.json()
        raw_segs = payload.get("segments") or []
        segments: list[TranscriptSegment] = []
        for s in raw_segs:
            txt = str(s.get("text") or "").strip()
            if not txt:
                continue
            segments.append(
                TranscriptSegment(
                    start=float(s.get("start") or 0.0),
                    end=float(s.get("end") or float(s.get("start") or 0.0)),
                    text=txt,
                )
            )
        if not segments and (payload.get("text") or "").strip():
            dur = float(payload.get("duration") or 0.0)
            segments.append(TranscriptSegment(start=0.0, end=dur, text=str(payload["text"]).strip()))
        duration = float(payload["duration"]) if payload.get("duration") is not None else (
            segments[-1].end if segments else None
        )
        return segments, payload.get("language") or language, duration, f"{provider}-whisper:{model_name}"

    # Gemini Flash audio/video transcription
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    model_name = os.environ.get("GEMINI_STT_MODEL", "gemini-2.5-flash")
    if log:
        log(f"Transcribing audio via Gemini ({model_name})...")
    raw_bytes = audio_path.read_bytes()
    if len(raw_bytes) > 19 * 1024 * 1024:
        raise RuntimeError(
            "Media file exceeds 19 MB inline Gemini limit; configure GROQ_API_KEY or OPENAI_API_KEY for larger files."
        )
    prompt_txt = (
        "Transcribe all spoken dialogue verbatim. Return ONLY valid JSON with this exact shape: "
        '{"language":"en","segments":[{"start":0.0,"end":4.5,"text":"..."}]}. '
        "Do not wrap in markdown code fences."
    )
    if language:
        prompt_txt += f" Spoken language hint: {language}."
    if initial_prompt:
        prompt_txt += f" Vocabulary hint: {initial_prompt}."

    resp = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
        params={"key": api_key},
        json={
            "contents": [
                {
                    "parts": [
                        {"text": prompt_txt},
                        {
                            "inline_data": {
                                "mime_type": mime,
                                "data": base64.b64encode(raw_bytes).decode("ascii"),
                            }
                        },
                    ]
                }
            ],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        },
        timeout=120,
    )
    if not resp.ok:
        raise RuntimeError(f"Gemini STT API error ({resp.status_code}): {resp.text[:300]}")
    body = resp.json()
    text_out = (
        (((body.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [{}])[0].get(
            "text"
        )
        or ""
    ).strip()
    text_out = re.sub(r"^```(?:json)?\s*|\s*```$", "", text_out)
    parsed = json.loads(text_out)
    segments = [
        TranscriptSegment(
            start=float(s.get("start") or 0.0),
            end=float(s.get("end") or float(s.get("start") or 0.0)),
            text=str(s.get("text") or "").strip(),
        )
        for s in (parsed.get("segments") or [])
        if str(s.get("text") or "").strip()
    ]
    duration = segments[-1].end if segments else None
    return segments, parsed.get("language") or language, duration, f"gemini:{model_name}"


def transcribe_with_whisper(
    audio_path: Path,
    model_size: str = "base",
    language: str | None = None,
    device: str = "auto",
    compute_type: str = "auto",
    beam_size: int = 2,
    batch_size: int = 8,
    initial_prompt: str | None = None,
    log: LogFn | None = None,
    on_progress: ProgressFn | None = None,
    on_segment: SegmentFn | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[list[TranscriptSegment], str | None, float | None]:
    if not _has_local_whisper():
        segments, det_lang, dur, _provider_tag = _transcribe_with_cloud_stt(
            audio_path,
            language=language,
            initial_prompt=initial_prompt,
            log=log,
        )
        if on_segment:
            for seg in segments:
                on_segment(seg)
        return segments, det_lang, dur

    from faster_whisper import BatchedInferencePipeline

    if cancel_event and cancel_event.is_set():
        raise TranscriptionCancelled("Transcription cancelled.")

    # Load model weights and decode audio concurrently for faster startup.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        model_future = executor.submit(
            _get_whisper_model,
            model_size,
            device,
            compute_type,
            log=log,
        )
        audio_future = executor.submit(
            _decode_audio_ffmpeg,
            audio_path,
            cancel_event=cancel_event,
        )
        done, _pending = concurrent.futures.wait(
            [model_future, audio_future],
            return_when=concurrent.futures.FIRST_EXCEPTION,
        )
        for fut in done:
            exc = fut.exception()
            if exc is not None:
                raise exc
        audio = audio_future.result()
        model, resolved_device, resolved_compute = model_future.result()

    if cancel_event and cancel_event.is_set():
        raise TranscriptionCancelled("Transcription cancelled.")

    audio_duration = len(audio) / 16000.0 if len(audio) > 0 else 0.0

    use_batched = batch_size > 1 and audio_duration >= 15.0
    t_start = time.perf_counter()

    prompt = initial_prompt.strip() if initial_prompt and initial_prompt.strip() else None
    transcribe_kwargs: dict[str, Any] = {
        "language": language,
        "beam_size": beam_size,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 500},
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.6,
        "compression_ratio_threshold": 2.4,
        "repetition_penalty": 1.1,
        "hallucination_silence_threshold": 1.0,
    }
    if prompt is not None:
        transcribe_kwargs["initial_prompt"] = prompt

    if use_batched:
        pipeline = BatchedInferencePipeline(model=model)
        transcribe_kwargs["batch_size"] = batch_size
        filtered_kwargs = _filter_supported_kwargs(pipeline.transcribe, transcribe_kwargs)
        raw_segments, info = pipeline.transcribe(audio, **filtered_kwargs)
    else:
        filtered_kwargs = _filter_supported_kwargs(model.transcribe, transcribe_kwargs)
        raw_segments, info = model.transcribe(audio, **filtered_kwargs)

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
    last_touch_time = t_start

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
        if (now - last_touch_time) >= 30.0:
            _MODEL_CACHE.touch()
            last_touch_time = now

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

    _MODEL_CACHE.touch()

    before_filter = len(segments)
    segments = _filter_quiet_hallucinations(audio, segments)
    dropped = before_filter - len(segments)
    if dropped > 0 and log:
        log(f"Filtered {dropped} quiet hallucination segment(s).")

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
    initial_prompt: str | None = None,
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
    if is_image_source(source):
        logger(f"Image source detected: {source}")
        return extract_text_from_image(
            source,
            language=language,
            keep_image_dir=keep_audio_dir,
            log=logger,
        )

    if is_pdf_url(source):
        logger(f"PDF document URL detected; scraping via Context.dev: {source}")
        return scrape_webpage_or_pdf(source)

    if is_instagram_url(source):
        source = normalize_instagram_url(source)
    elif is_twitter_url(source):
        source = normalize_twitter_url(source)

    logger(f"Inspecting source: {source}")
    try:
        metadata: VideoMetadata = get_video_metadata(source)
    except Exception as meta_exc:
        if is_url(source) and "unsupported url" in str(meta_exc).lower():
            if has_context_dev_key():
                logger("Non-video webpage detected; scraping clean Markdown via Context.dev...")
                return scrape_webpage_or_pdf(source)
            raise RuntimeError(
                "This URL is a webpage/article (not a supported video stream). "
                "Set CONTEXT_DEV_API_KEY on the server to scrape webpages and PDFs into Markdown & Skills."
            ) from meta_exc
        raise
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
                if has_context_dev_key():
                    try:
                        logger("YouTube direct captions unavailable; checking Context.dev YouTube transcription...")
                        c_segs, c_lang = scrape_youtube_transcript(source)
                        if c_segs:
                            logger(
                                f"Fetched {len(c_segs)} YouTube transcript segments via Context.dev [{c_lang}]."
                            )
                            return TranscriptResult(
                                metadata=metadata,
                                segments=c_segs,
                                method="context-dev-youtube",
                                language=c_lang,
                                model=None,
                            )
                    except Exception as ctx_exc:
                        logger(f"Context.dev YouTube fallback skipped ({ctx_exc}).")
                if mode == "captions":
                    raise RuntimeError(f"Failed to fetch YouTube captions: {exc}") from exc
                logger(f"YouTube captions unavailable ({exc}); falling back to Whisper.")
        elif (
            is_direct_media_url(source)
            or is_instagram_url(source)
            or is_twitter_url(source)
            or is_tiktok_url(source)
        ):
            if mode == "captions":
                raise RuntimeError(
                    "Captions mode is not supported for Instagram Reels, TikTok, X/Twitter videos, or direct media URLs. "
                    "Use Auto or Whisper mode."
                )
            kind_label = (
                "Instagram Reel"
                if is_instagram_url(source)
                else (
                    "TikTok video"
                    if is_tiktok_url(source)
                    else ("X/Twitter video" if is_twitter_url(source) else "Direct media URL")
                )
            )
            logger(f"{kind_label} detected; proceeding directly to Whisper transcription.")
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

    temp_dir = Path(tempfile.mkdtemp(prefix="vt-audio-")) if keep_audio_dir is None else None
    try:
        work_dir = keep_audio_dir if keep_audio_dir is not None else temp_dir
        assert work_dir is not None
        logger("Downloading/extracting audio...")
        audio_path = prepare_audio(source, work_dir, copy_local=keep_audio_dir is not None)
        if keep_audio_dir is not None:
            keep_resolved = keep_audio_dir.resolve()
            if audio_path.parent.resolve() != keep_resolved or not audio_path.name.startswith(
                "audio."
            ):
                ext = audio_path.suffix.lower() or ".bin"
                dest = keep_resolved / f"audio{ext}"
                if audio_path.resolve() != dest:
                    shutil.copy2(audio_path, dest)
                audio_path = dest
        logger(f"Audio ready: {audio_path}")

        segments, detected_lang, whisper_duration = transcribe_with_whisper(
            audio_path,
            model_size=model_size,
            language=language,
            device=device,
            compute_type=compute_type,
            beam_size=beam_size,
            batch_size=batch_size,
            initial_prompt=initial_prompt,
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
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)
