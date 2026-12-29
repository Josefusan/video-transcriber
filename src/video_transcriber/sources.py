from __future__ import annotations

import json
import re
import shutil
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

_IMAGE_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".heic",
    ".heif",
    ".tif",
    ".tiff",
    ".bmp",
    ".gif",
}


def is_url(source: str) -> bool:
    parsed = urlparse(source.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def is_image_url(source: str) -> bool:
    if not is_url(source):
        return False
    parsed = urlparse(source.strip())
    if Path(parsed.path.lower()).suffix in _IMAGE_EXTS:
        return True
    # Common CDN image query formats (e.g. pbs.twimg.com/media/... ?format=jpg)
    qs = parse_qs(parsed.query)
    fmt = (qs.get("format") or [""])[0].lower()
    return f".{fmt}" in _IMAGE_EXTS


def is_image_file(source: str) -> bool:
    if is_url(source):
        return False
    return Path(source.strip()).suffix.lower() in _IMAGE_EXTS


def is_image_source(source: str) -> bool:
    return is_image_file(source) or is_image_url(source)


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
    if is_image_source(source):
        if is_url(source):
            parsed = urlparse(source.strip())
            stem = Path(parsed.path).stem or "image"
            return VideoMetadata(
                source=source,
                title=stem,
                is_url=True,
                channel="Image",
                extractor="image-ocr",
                webpage_url=source,
            )
        path = Path(source).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        return VideoMetadata(
            source=str(path),
            title=path.stem,
            is_url=False,
            channel="Image",
            extractor="image-ocr",
        )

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


def prepare_audio(source: str, work_dir: Path, *, copy_local: bool = False) -> Path:
    """Download or locate audio suitable for Whisper transcription without redundant transcoding."""
    work_dir.mkdir(parents=True, exist_ok=True)

    if is_url(source):
        out_template = str(work_dir / "audio.%(ext)s")
        ydl_opts = {
            "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best",
            "outtmpl": out_template,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "concurrent_fragment_downloads": 4,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([source])

        candidates = sorted(
            p for p in work_dir.glob("audio.*") if not p.name.endswith(".part")
        )
        if not candidates:
            raise RuntimeError("yt-dlp finished but no audio file was produced.")
        return candidates[0]

    local_path = Path(source).expanduser().resolve()
    if not local_path.exists():
        raise FileNotFoundError(f"Local file not found: {local_path}")
    if copy_local:
        ext = local_path.suffix.lower() or ".bin"
        dest = work_dir / f"audio{ext}"
        if local_path != dest.resolve():
            shutil.copy2(local_path, dest)
        return dest
    return local_path
