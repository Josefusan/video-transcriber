from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yt_dlp

from .models import VideoMetadata

_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}

_DIRECT_MEDIA_EXTS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
    ".flv",
    ".m4v",
    ".mp3",
    ".wav",
    ".m4a",
    ".flac",
    ".ogg",
    ".aac",
    ".opus",
}


def is_url(source: str) -> bool:
    parsed = urlparse(source.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def is_direct_media_url(source: str) -> bool:
    if not is_url(source):
        return False
    path = urlparse(source.strip()).path.lower()
    return Path(path).suffix in _DIRECT_MEDIA_EXTS


def extract_youtube_id(url: str) -> str | None:
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower().split(":")[0]
    if host not in _YOUTUBE_HOSTS:
        return None

    if host.endswith("youtu.be"):
        vid = parsed.path.lstrip("/").split("/")[0]
        return vid or None

    path = parsed.path.rstrip("/")
    if path == "/watch":
        qs = parse_qs(parsed.query)
        vals = qs.get("v")
        return vals[0] if vals else None

    for prefix in ("/shorts/", "/embed/", "/live/", "/v/"):
        if path.startswith(prefix):
            vid = path[len(prefix) :].split("/")[0]
            return vid or None

    return None


def slugify(text: str, max_len: int = 80) -> str:
    cleaned = re.sub(r"[^\w\s-]", "", text, flags=re.ASCII).strip().lower()
    cleaned = re.sub(r"[-\s]+", "-", cleaned)
    return (cleaned[:max_len].rstrip("-")) or "video"


def _probe_local_duration(path: Path) -> float | None:
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        dur = data.get("format", {}).get("duration")
        return float(dur) if dur is not None else None
    except Exception:
        return None


def get_video_metadata(source: str) -> VideoMetadata:
    if not is_url(source):
        path = Path(source).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Local file not found: {path}")
        return VideoMetadata(
            source=str(path),
            title=path.stem,
            is_url=False,
            duration_seconds=_probe_local_duration(path),
            extractor="local",
        )

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(source, download=False)

    upload_date = info.get("upload_date")
    if upload_date and len(upload_date) == 8:
        upload_date = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:8]}"

    channel = (info.get("channel") or info.get("uploader") or "").strip() or None
    return VideoMetadata(
        source=source,
        title=(info.get("title") or "Untitled Video").strip(),
        is_url=True,
        channel=channel,
        duration_seconds=float(info["duration"]) if info.get("duration") is not None else None,
        upload_date=upload_date,
        video_id=info.get("id") or extract_youtube_id(source),
        extractor=info.get("extractor_key") or info.get("extractor"),
        webpage_url=info.get("webpage_url") or source,
    )


def prepare_audio(source: str, work_dir: Path) -> Path:
    """Download or extract audio suitable for Whisper transcription."""
    work_dir.mkdir(parents=True, exist_ok=True)

    if is_url(source):
        out_template = str(work_dir / "audio.%(ext)s")
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": out_template,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "128",
                }
            ],
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([source])

        candidates = sorted(work_dir.glob("audio.*"))
        if not candidates:
            raise RuntimeError("yt-dlp finished but no audio file was produced.")
        return candidates[0]

    local_path = Path(source).expanduser().resolve()
    if not local_path.exists():
        raise FileNotFoundError(f"Local file not found: {local_path}")

    wav_path = work_dir / f"{local_path.stem}.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(local_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(wav_path),
        ],
        capture_output=True,
        check=True,
    )
    return wav_path
