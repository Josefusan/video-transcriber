from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import mimetypes
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route

from .context_dev import ContextDevError, has_context_dev_key, scrape_webpage_or_pdf
from .formatters import (
    format_timestamp,
    render_json,
    render_markdown,
    render_srt,
    render_text,
    write_outputs,
)
from .models import TranscriptSegment
from .ocr import IMAGE_EXTENSIONS, detect_ocr_engine, extract_text_from_images
from .skills import (
    build_skill_bundle_zip,
    extract_skills,
    load_skill_bundle,
    load_transcript_result,
    record_naming_memory,
    rename_skill_in_bundle,
    sanitize_skill_filename,
    write_skill_bundle,
)
from .sources import get_video_metadata, is_image_source, slugify
from .transcribers import (
    TranscriptionCancelled,
    detect_best_device,
    detect_cloud_stt_provider,
    transcribe_video,
)

try:
    from .formatters import render_vtt
except ImportError:  # pragma: no cover - fallback if formatters lacks render_vtt

    def render_vtt(result: Any) -> str:
        return "WEBVTT\n"


_STATIC_DIR = Path(__file__).parent / "static"
_SAFE_SLUG_RE = re.compile(r"^[a-zA-Z0-9._-]+$")
_PROGRESS_RE = re.compile(r"Whisper progress:\s*(\d+)%")
_OCR_PROGRESS_RE = re.compile(r"OCR\s+(\d+)/(\d+)")
_ALL_FORMATS = ("md", "txt", "srt", "vtt", "json")
_SUPPORTED_FORMATS = set(_ALL_FORMATS)
_AUDIO_EXTENSIONS = (".m4a", ".mp3", ".webm", ".wav", ".ogg", ".opus", ".mp4", ".flac", ".aac")
_AUDIO_MIME_FALLBACKS = {
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".mp4": "video/mp4",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
}


@dataclass
class JobState:
    id: str
    source_label: str
    mode: str
    model: str
    status: str = "queued"  # queued | running | completed | cancelled | error
    stage: str = "Queued"
    progress: int = 0
    speed_x: float | None = None
    eta_seconds: float | None = None
    logs: list[str] = field(default_factory=list)
    live_segments: list[dict[str, Any]] = field(default_factory=list)
    slug: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = field(
        default_factory=list
    )

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_label": self.source_label,
            "mode": self.mode,
            "model": self.model,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "speed_x": self.speed_x,
            "eta_seconds": self.eta_seconds,
            "logs": list(self.logs),
            "live_segments": list(self.live_segments[-50:]),
            "slug": self.slug,
            "error": self.error,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        event = {"type": event_type, **payload}
        for loop, queue in list(self.subscribers):
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, event)


def _safe_transcript_dir(base_dir: Path, slug: str) -> Path | None:
    if not slug or not _SAFE_SLUG_RE.match(slug):
        return None
    resolved_base = base_dir.resolve()
    target = (resolved_base / slug).resolve()
    if resolved_base not in target.parents:
        return None
    return target


_IMAGE_MIME_FALLBACKS = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


def _find_image_file(folder: Path) -> Path | None:
    gallery = folder / "images"
    if gallery.is_dir():
        imgs = sorted(
            p for p in gallery.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if imgs:
            return imgs[0]
    for ext in sorted(IMAGE_EXTENSIONS):
        candidate = folder / f"image{ext}"
        if candidate.is_file():
            return candidate
    return None


def _list_image_gallery(folder: Path) -> list[str]:
    gallery = folder / "images"
    if gallery.is_dir():
        imgs = sorted(
            p.name for p in gallery.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if imgs:
            return imgs
    single = _find_image_file(folder)
    return [single.name] if single is not None else []


def _find_audio_file(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    for ext in _AUDIO_EXTENSIONS:
        candidate = folder / f"audio{ext}"
        if candidate.is_file():
            return candidate
    for entry in folder.iterdir():
        if entry.is_file() and entry.stem == "audio" and entry.suffix.lower() in _AUDIO_EXTENSIONS:
            return entry
    return None


def _extract_glimpse(text: str, pattern: re.Pattern[str]) -> tuple[str, str, str] | None:
    clean = re.sub(r"\s+", " ", text).strip()
    match_obj = pattern.search(clean)
    if match_obj is None:
        return None
    idx, end = match_obj.start(), match_obj.end()
    before_start = max(0, idx - 35)
    after_end = min(len(clean), end + 65)
    before = clean[before_start:idx]
    matched = clean[idx:end]
    after = clean[end:after_end]
    if before_start > 0:
        before = "…" + before.lstrip()
    if after_end < len(clean):
        after = after.rstrip() + "…"
    return before, matched, after


def _list_saved_transcripts(transcripts_dir: Path) -> list[dict[str, Any]]:
    if not transcripts_dir.exists():
        return []

    items: list[dict[str, Any]] = []
    for entry in sorted(transcripts_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not entry.is_dir():
            continue
        json_path = entry / "transcript.json"
        md_path = entry / "transcript.md"
        txt_path = entry / "transcript.txt"
        if not (json_path.exists() or md_path.exists()):
            continue

        formats = [
            fmt
            for fmt in _ALL_FORMATS
            if (entry / f"transcript.{fmt}").exists()
        ]
        mtime = entry.stat().st_mtime
        has_audio = bool(_find_audio_file(entry))
        has_image = bool(_find_image_file(entry))

        if json_path.exists():
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                meta = data.get("metadata") or {}
                segments = data.get("segments") or []
                full_text = " ".join(s.get("text", "") for s in segments)
                is_img = (meta.get("extractor") or "").lower() == "image-ocr" or has_image
                dur = None if is_img else meta.get("duration_seconds")
                if not is_img and dur is None and segments:
                    dur = segments[-1].get("end")
                items.append(
                    {
                        "slug": entry.name,
                        "title": meta.get("title") or entry.name,
                        "channel": meta.get("channel"),
                        "source": meta.get("webpage_url") or meta.get("source"),
                        "upload_date": meta.get("upload_date"),
                        "duration_seconds": dur,
                        "duration_formatted": format_timestamp(dur) if dur is not None else None,
                        "method": data.get("method"),
                        "model": data.get("model"),
                        "language": data.get("language"),
                        "segment_count": data.get("segment_count", len(segments)),
                        "word_count": len(full_text.split()),
                        "formats": formats,
                        "has_audio": has_audio,
                        "has_image": has_image,
                        "source_kind": "image" if is_img else "video",
                        "updated_at": mtime,
                    }
                )
                continue
            except Exception:
                pass

        text = (txt_path if txt_path.exists() else md_path).read_text(encoding="utf-8")
        items.append(
            {
                "slug": entry.name,
                "title": entry.name,
                "channel": None,
                "source": None,
                "upload_date": None,
                "duration_seconds": None,
                "duration_formatted": None,
                "method": None,
                "model": None,
                "language": None,
                "segment_count": 0,
                "word_count": len(text.split()),
                "formats": formats,
                "has_audio": has_audio,
                "has_image": has_image,
                "source_kind": "image" if has_image else "video",
                "updated_at": mtime,
            }
        )

    return items


def _search_transcripts(
    transcripts_dir: Path,
    query: str,
    *,
    limit: int = 50,
) -> list[dict[str, Any]]:
    cleaned_query = query.strip()
    if not cleaned_query or not transcripts_dir.exists():
        return []

    pattern = re.compile(re.escape(cleaned_query), re.IGNORECASE)
    ranked: list[tuple[bool, int, float, dict[str, Any]]] = []

    for entry in transcripts_dir.iterdir():
        if not entry.is_dir():
            continue
        json_path = entry / "transcript.json"
        md_path = entry / "transcript.md"
        txt_path = entry / "transcript.txt"
        if not (json_path.exists() or md_path.exists() or txt_path.exists()):
            continue

        mtime = entry.stat().st_mtime
        title = entry.name
        channel = ""
        segments: list[dict[str, Any]] = []

        if json_path.exists():
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                meta = data.get("metadata") or {}
                title = str(meta.get("title") or entry.name)
                channel = str(meta.get("channel") or "")
                raw_segments = data.get("segments")
                if isinstance(raw_segments, list):
                    segments = raw_segments
            except Exception:
                pass

        title_hits = len(pattern.findall(title))
        channel_hits = len(pattern.findall(channel)) if channel else 0
        body_hits = 0
        first_ts: str | None = None
        first_start: float | None = None
        glimpse: tuple[str, str, str] | None = None

        if segments:
            for seg in segments:
                seg_text = str(seg.get("text") or "")
                hits = len(pattern.findall(seg_text))
                if hits > 0:
                    body_hits += hits
                    if glimpse is None:
                        glimpse = _extract_glimpse(seg_text, pattern)
                        raw_start = seg.get("start")
                        if raw_start is not None:
                            try:
                                first_start = float(raw_start)
                                first_ts = format_timestamp(first_start)
                            except (TypeError, ValueError):
                                first_start = None
                                first_ts = None

        if body_hits == 0:
            fallback_path = txt_path if txt_path.exists() else (md_path if md_path.exists() else None)
            if fallback_path is not None:
                try:
                    raw_text = fallback_path.read_text(encoding="utf-8")
                    body_hits = len(pattern.findall(raw_text))
                    if body_hits > 0 and glimpse is None:
                        glimpse = _extract_glimpse(raw_text, pattern)
                except Exception:
                    pass

        hit_count = title_hits + channel_hits + body_hits
        if hit_count == 0:
            continue

        if glimpse is None:
            if title_hits > 0:
                glimpse = _extract_glimpse(title, pattern)
            elif channel_hits > 0:
                glimpse = _extract_glimpse(channel, pattern)

        before, matched, after = glimpse if glimpse is not None else ("", cleaned_query, "")
        item = {
            "slug": entry.name,
            "title": title,
            "updated_at": mtime,
            "hit_count": hit_count,
            "ts": first_ts,
            "start": first_start,
            "before": before,
            "match": matched,
            "after": after,
        }
        ranked.append((title_hits > 0, hit_count, mtime, item))

    ranked.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
    return [row[3] for row in ranked[:limit]]


def _read_saved_transcript(transcripts_dir: Path, slug: str) -> dict[str, Any] | None:
    target = _safe_transcript_dir(transcripts_dir, slug)
    if target is None or not target.is_dir():
        return None

    json_path = target / "transcript.json"
    md_path = target / "transcript.md"
    txt_path = target / "transcript.txt"
    srt_path = target / "transcript.srt"
    vtt_path = target / "transcript.vtt"

    if not any(p.exists() for p in (json_path, md_path, txt_path, srt_path, vtt_path)):
        return None

    data: dict[str, Any] = {}
    if json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))

    meta = data.get("metadata") or {"title": slug}
    segments = data.get("segments") or []
    image_path = _find_image_file(target)
    is_img = (meta.get("extractor") or "").lower() == "image-ocr" or bool(image_path)
    dur = None if is_img else meta.get("duration_seconds")
    if not is_img and dur is None and segments:
        dur = segments[-1].get("end")
    meta["duration_seconds"] = dur
    meta["duration_formatted"] = format_timestamp(dur) if dur is not None else None

    md_content = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
    txt_content = txt_path.read_text(encoding="utf-8") if txt_path.exists() else ""
    srt_content = srt_path.read_text(encoding="utf-8") if srt_path.exists() else ""
    vtt_content = vtt_path.read_text(encoding="utf-8") if vtt_path.exists() else ""
    json_content = json_path.read_text(encoding="utf-8") if json_path.exists() else "{}"

    audio_path = _find_audio_file(target)
    gallery_names = _list_image_gallery(target)
    gallery_dir = target / "images"
    if gallery_dir.is_dir() and gallery_names:
        image_urls = [f"/api/transcripts/{slug}/images/{name}" for name in gallery_names]
    elif image_path:
        image_urls = [f"/api/transcripts/{slug}/image"]
    else:
        image_urls = []
    word_count = len((txt_content or " ".join(s.get("text", "") for s in segments)).split())
    return {
        "slug": slug,
        "metadata": meta,
        "method": data.get("method"),
        "model": data.get("model"),
        "language": data.get("language"),
        "segment_count": data.get("segment_count", len(segments)),
        "word_count": word_count,
        "segments": segments,
        "has_audio": bool(audio_path),
        "audio_url": f"/api/transcripts/{slug}/audio" if audio_path else None,
        "has_image": bool(image_path),
        "image_url": image_urls[0] if image_urls else None,
        "image_urls": image_urls,
        "image_count": len(image_urls),
        "source_kind": "image" if is_img else "video",
        "formats": {
            "md": md_content,
            "txt": txt_content,
            "srt": srt_content,
            "vtt": vtt_content,
            "json": json_content,
        },
        "available_formats": [
            fmt
            for fmt in _ALL_FORMATS
            if (target / f"transcript.{fmt}").exists()
        ],
    }


def _infer_stage_and_progress(message: str, current_progress: int) -> tuple[str | None, int]:
    lower = message.lower()
    ocr_m = _OCR_PROGRESS_RE.search(message)
    if ocr_m:
        done_i, total_i = int(ocr_m.group(1)), max(1, int(ocr_m.group(2)))
        pct = 20 + int((done_i / total_i) * 74)
        return f"OCR {done_i}/{total_i}", max(current_progress, min(pct, 95))
    if "downloading image" in lower:
        return "Downloading images", max(current_progress, 15)
    if "running local ocr" in lower:
        return "Extracting text (OCR)", max(current_progress, 22)
    if "compiling native macos apple vision" in lower:
        return "Compiling Vision OCR", max(current_progress, 18)
    if "extracted" in lower and "text block" in lower:
        return "Formatting & saving", max(current_progress, 90)
    if "inspecting source" in lower:
        return "Inspecting source", max(current_progress, 6)
    if "checking youtube captions" in lower or "checking site subtitles" in lower:
        return "Checking captions", max(current_progress, 14)
    if "fetched" in lower and ("caption" in lower or "subtitle" in lower):
        return "Formatting transcript", max(current_progress, 88)
    if "downloading/extracting audio" in lower:
        return "Downloading audio", max(current_progress, 18)
    if "audio ready" in lower:
        return "Audio ready", max(current_progress, 28)
    if "using cached faster-whisper" in lower:
        return "Model cached (ready)", max(current_progress, 34)
    if "loading faster-whisper" in lower:
        return "Loading Whisper model", max(current_progress, 32)
    if "transcribing audio" in lower:
        return "Transcribing", max(current_progress, 36)
    match = _PROGRESS_RE.search(message)
    if match:
        pct = int(match.group(1))
        mapped = 36 + int(pct * 0.60)
        return f"Transcribing ({pct}%)", max(current_progress, min(mapped, 96))
    if "whisper transcription complete" in lower:
        return "Saving files", max(current_progress, 97)
    return None, current_progress


def _load_org(org_path: Path) -> dict[str, Any]:
    """Load persisted sidebar folders, pinned slugs, and folder assignments."""
    empty: dict[str, Any] = {"folders": [], "pinned": [], "assignments": {}}
    if not org_path.exists():
        return empty
    try:
        raw = json.loads(org_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return empty
    except Exception:
        return empty

    folders: list[dict[str, Any]] = []
    valid_folder_ids: set[str] = set()
    for entry in raw.get("folders") or []:
        if not isinstance(entry, dict):
            continue
        fid = str(entry.get("id") or "").strip()
        name = re.sub(r"[\r\n]+", " ", str(entry.get("name") or "")).strip()
        if not fid or not name or fid in valid_folder_ids:
            continue
        valid_folder_ids.add(fid)
        folders.append(
            {
                "id": fid,
                "name": name[:80],
                "collapsed": bool(entry.get("collapsed", False)),
            }
        )

    pinned: list[str] = []
    seen_pins: set[str] = set()
    for slug in raw.get("pinned") or []:
        if isinstance(slug, str) and slug and slug not in seen_pins:
            seen_pins.add(slug)
            pinned.append(slug)

    assignments: dict[str, str] = {}
    raw_assign = raw.get("assignments")
    if isinstance(raw_assign, dict):
        for slug, fid in raw_assign.items():
            if isinstance(slug, str) and slug and isinstance(fid, str) and fid in valid_folder_ids:
                assignments[slug] = fid

    return {"folders": folders, "pinned": pinned, "assignments": assignments}


def _save_org(org_path: Path, org: dict[str, Any]) -> None:
    """Atomically persist sidebar folders, pins, and folder assignments."""
    org_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(org, indent=2, ensure_ascii=False) + "\n"
    tmp_path = org_path.with_name(f"{org_path.name}.{uuid.uuid4().hex[:6]}.tmp")
    tmp_path.write_text(payload, encoding="utf-8")
    tmp_path.replace(org_path)


_SESSION_COOKIE_NAME = "vt_session"

_LOGIN_HTML = """<!doctype html>
<html lang="en" class="dark">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Video Transcriber — Sign In</title>
  <style>
    :root { --paper:#0b0b0c; --ink:#f5f5f5; --quiet:#8e8e93; --line:rgba(255,255,255,.11); --fill:rgba(255,255,255,.06); --red:#ff453a; }
    * { box-sizing: border-box; }
    body { margin:0; min-height:100vh; display:grid; place-items:center; background:var(--paper); color:var(--ink); font-family:-apple-system,BlinkMacSystemFont,"Inter",sans-serif; padding:24px; }
    .card { width:100%; max-width:340px; border:1px solid var(--line); border-radius:16px; padding:28px 24px; background:rgba(255,255,255,.02); }
    h1 { margin:0 0 6px; font-size:16px; font-weight:600; letter-spacing:-0.01em; }
    p { margin:0 0 18px; font-size:12px; color:var(--quiet); line-height:1.5; }
    input { width:100%; height:38px; padding:0 12px; border-radius:9px; border:1px solid var(--line); background:var(--fill); color:var(--ink); font-size:13px; outline:none; }
    input:focus { border-color:var(--ink); }
    button { width:100%; height:38px; margin-top:10px; border:0; border-radius:9px; background:var(--ink); color:var(--paper); font-size:13px; font-weight:600; cursor:pointer; }
    button:hover { opacity:.9; }
    .err { margin-top:10px; font-size:12px; color:var(--red); min-height:16px; }
  </style>
</head>
<body>
  <form class="card" id="f">
    <h1>Video Transcriber Studio</h1>
    <p>Enter your access password to unlock your library and transcription engine.</p>
    <input id="pw" type="password" placeholder="Access password" autocomplete="current-password" required autofocus />
    <button type="submit">Unlock</button>
    <div class="err" id="err"></div>
  </form>
  <script>
    document.getElementById('f').addEventListener('submit', async (e) => {
      e.preventDefault();
      const err = document.getElementById('err');
      err.textContent = '';
      const res = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ password: document.getElementById('pw').value }),
      });
      if (res.ok) { window.location.href = '/'; return; }
      const d = await res.json().catch(() => ({}));
      err.textContent = d.error || 'Incorrect password';
    });
  </script>
</body>
</html>
"""


def _session_token_for_password(password: str) -> str:
    return hmac.new(
        password.encode("utf-8"),
        b"video-transcriber-session-v1",
        hashlib.sha256,
    ).hexdigest()


def _request_has_valid_auth(request: Request, password: str) -> bool:
    expected_token = _session_token_for_password(password)
    cookie_val = request.cookies.get(_SESSION_COOKIE_NAME) or ""
    if cookie_val and hmac.compare_digest(cookie_val, expected_token):
        return True
    auth_header = (request.headers.get("authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if hmac.compare_digest(token, password):
            return True
    elif auth_header.lower().startswith("basic "):
        try:
            decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
            _, _, supplied_pw = decoded.partition(":")
            if hmac.compare_digest(supplied_pw, password):
                return True
        except Exception:
            pass
    return False


def create_app(
    transcripts_dir: Path | None = None,
    access_password: str | None = None,
) -> Starlette:
    is_serverless = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
    env_dir = os.environ.get("VT_TRANSCRIPTS_DIR")
    default_dir = Path("/tmp/vt-transcripts") if is_serverless else (Path.cwd() / "transcripts")
    resolved_dir = transcripts_dir or (Path(env_dir) if env_dir else default_dir)
    base_dir = resolved_dir.expanduser().resolve()
    configured_password = (
        access_password
        if access_password is not None
        else os.environ.get("VT_ACCESS_PASSWORD", "")
    ).strip()
    naming_memory_path = base_dir / ".skill-naming-memory.json"
    org_path = base_dir / ".library-organization.json"
    org_lock = threading.Lock()
    jobs: dict[str, JobState] = {}
    jobs_lock = threading.Lock()

    async def login_page(_request: Request) -> Response:
        return HTMLResponse(_LOGIN_HTML)

    async def auth_login(request: Request) -> Response:
        if not configured_password:
            return JSONResponse({"authenticated": True, "auth_enabled": False})
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
        supplied = str((body or {}).get("password") or "")
        if not hmac.compare_digest(supplied, configured_password):
            return JSONResponse({"error": "Incorrect password."}, status_code=401)
        is_https = (
            request.url.scheme == "https"
            or (request.headers.get("x-forwarded-proto") or "").lower() == "https"
        )
        resp = JSONResponse({"authenticated": True})
        resp.set_cookie(
            key=_SESSION_COOKIE_NAME,
            value=_session_token_for_password(configured_password),
            httponly=True,
            samesite="lax",
            secure=is_https,
            max_age=60 * 60 * 24 * 30,
            path="/",
        )
        return resp

    async def auth_logout(_request: Request) -> Response:
        resp = JSONResponse({"authenticated": False})
        resp.delete_cookie(key=_SESSION_COOKIE_NAME, path="/")
        return resp

    class _PasswordGateMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            if not configured_password:
                return await call_next(request)
            if request.method == "OPTIONS":
                return await call_next(request)
            path = request.url.path
            if path in {"/api/health", "/login", "/api/auth/login", "/api/auth/logout"}:
                return await call_next(request)
            if _request_has_valid_auth(request, configured_password):
                return await call_next(request)
            if path.startswith("/api/") or path == "/mcp":
                return JSONResponse({"error": "Authentication required."}, status_code=401)
            return HTMLResponse(_LOGIN_HTML, status_code=401)

    async def index(_request: Request) -> Response:
        html_path = _STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    async def health(_request: Request) -> JSONResponse:
        best_device, best_compute = detect_best_device()
        return JSONResponse(
            {
                "status": "ok",
                "transcripts_dir": str(base_dir),
                "device": best_device,
                "compute_type": best_compute,
            }
        )

    async def capabilities(_request: Request) -> JSONResponse:
        best_device, best_compute = detect_best_device()
        return JSONResponse(
            {
                "device": best_device,
                "compute_type": best_compute,
                "ocr_engine": detect_ocr_engine(),
                "cloud_stt": detect_cloud_stt_provider(),
                "context_dev_configured": has_context_dev_key(),
                "serverless": is_serverless,
                "cpu_count": os.cpu_count() or 4,
                "recommended_model": "turbo",
                "models": ["tiny", "base", "small", "turbo", "distil-large-v3", "medium", "large-v3"],
            }
        )

    async def search_transcripts(request: Request) -> JSONResponse:
        q = (request.query_params.get("q") or "").strip()
        results = _search_transcripts(base_dir, q, limit=50) if q else []
        return JSONResponse({"query": q, "results": results})

    async def list_transcripts(_request: Request) -> JSONResponse:
        items = _list_saved_transcripts(base_dir)
        with org_lock:
            org = _load_org(org_path)
        existing_slugs = {item["slug"] for item in items}
        pinned_order = [s for s in org["pinned"] if s in existing_slugs]
        pinned_set = set(pinned_order)
        assignments = org["assignments"]
        for item in items:
            slug = item["slug"]
            item["pinned"] = slug in pinned_set
            item["folder_id"] = assignments.get(slug)
        return JSONResponse(
            {
                "items": items,
                "folders": org["folders"],
                "pinned": pinned_order,
            }
        )

    async def get_transcript(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        item = _read_saved_transcript(base_dir, slug)
        if item is None:
            return JSONResponse({"error": "Transcript not found"}, status_code=404)
        with org_lock:
            org = _load_org(org_path)
        item["pinned"] = slug in org["pinned"]
        item["folder_id"] = org["assignments"].get(slug)
        return JSONResponse(item)

    async def rename_transcript(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        target = _safe_transcript_dir(base_dir, slug)
        if target is None or not target.is_dir():
            return JSONResponse({"error": "Transcript not found"}, status_code=404)

        json_path = target / "transcript.json"
        md_path = target / "transcript.md"
        if not any((target / f"transcript.{fmt}").exists() for fmt in _ALL_FORMATS):
            return JSONResponse({"error": "Transcript not found"}, status_code=404)

        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

        if not isinstance(body, dict):
            return JSONResponse({"error": "Request body must be a JSON object."}, status_code=400)

        has_title = "title" in body
        has_pinned = "pinned" in body
        has_folder = "folder_id" in body

        if not (has_title or has_pinned or has_folder):
            return JSONResponse(
                {"error": "Provide at least one of: title, pinned, folder_id."},
                status_code=400,
            )

        new_title: str | None = None
        old_title: str | None = None

        if has_title:
            if not isinstance(body.get("title"), str):
                return JSONResponse({"error": "Title must be a non-empty string."}, status_code=400)
            new_title = re.sub(r"[\r\n]+", " ", body["title"]).strip()
            if not new_title:
                return JSONResponse({"error": "Title cannot be empty."}, status_code=400)
            if len(new_title) > 200:
                return JSONResponse(
                    {"error": "Title must be 200 characters or fewer."},
                    status_code=400,
                )

        if has_pinned and not isinstance(body.get("pinned"), bool):
            return JSONResponse({"error": "pinned must be a boolean."}, status_code=400)

        folder_val: str | None = None
        if has_folder:
            raw_fid = body.get("folder_id")
            if raw_fid is None or raw_fid == "":
                folder_val = None
            elif isinstance(raw_fid, str):
                folder_val = raw_fid.strip() or None
            else:
                return JSONResponse(
                    {"error": "folder_id must be a string or null."},
                    status_code=400,
                )

        if has_pinned or has_folder:
            with org_lock:
                org = _load_org(org_path)
                if has_folder and folder_val is not None:
                    valid_ids = {f["id"] for f in org["folders"]}
                    if folder_val not in valid_ids:
                        return JSONResponse({"error": "Folder not found."}, status_code=404)
                if has_pinned:
                    want_pin = bool(body["pinned"])
                    org["pinned"] = [s for s in org["pinned"] if s != slug]
                    if want_pin:
                        org["pinned"].insert(0, slug)
                if has_folder:
                    if folder_val is None:
                        org["assignments"].pop(slug, None)
                    else:
                        org["assignments"][slug] = folder_val
                _save_org(org_path, org)
                final_pinned = slug in org["pinned"]
                final_folder_id = org["assignments"].get(slug)
        else:
            with org_lock:
                org = _load_org(org_path)
            final_pinned = slug in org["pinned"]
            final_folder_id = org["assignments"].get(slug)

        if has_title and new_title is not None:
            if json_path.exists():
                data = json.loads(json_path.read_text(encoding="utf-8"))
                meta = data.get("metadata")
                if not isinstance(meta, dict):
                    meta = {}
                    data["metadata"] = meta
                if meta.get("title"):
                    old_title = str(meta["title"])
                meta["title"] = new_title
                json_path.write_text(
                    json.dumps(data, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )

            if md_path.exists():
                md_text = md_path.read_text(encoding="utf-8")
                lines = md_text.splitlines(keepends=True)
                replaced = False
                for idx, line in enumerate(lines):
                    stripped = line.lstrip()
                    if not stripped:
                        continue
                    if stripped.startswith("# "):
                        if old_title is None:
                            old_title = stripped[2:].strip()
                        eol = "\r\n" if line.endswith("\r\n") else ("\n" if line.endswith("\n") else "")
                        lines[idx] = f"# {new_title}{eol}"
                        replaced = True
                    break
                if replaced:
                    md_path.write_text("".join(lines), encoding="utf-8")
                else:
                    md_path.write_text(f"# {new_title}\n\n{md_text}", encoding="utf-8")

            if old_title is None:
                old_title = slug

        resp_payload: dict[str, Any] = {
            "slug": slug,
            "pinned": final_pinned,
            "folder_id": final_folder_id,
        }
        if has_title and new_title is not None:
            resp_payload["title"] = new_title
            resp_payload["previous_title"] = old_title
        return JSONResponse(resp_payload)

    async def stream_audio(request: Request) -> Response:
        slug = request.path_params["slug"]
        target = _safe_transcript_dir(base_dir, slug)
        if target is None:
            return JSONResponse({"error": "Invalid transcript slug"}, status_code=400)
        if not target.is_dir():
            return JSONResponse({"error": "Transcript not found"}, status_code=404)
        audio_path = _find_audio_file(target)
        if audio_path is None:
            return JSONResponse({"error": "Audio file not found"}, status_code=404)
        guessed, _ = mimetypes.guess_type(str(audio_path))
        media_type = guessed or _AUDIO_MIME_FALLBACKS.get(
            audio_path.suffix.lower(),
            "application/octet-stream",
        )
        return FileResponse(audio_path, media_type=media_type)

    async def stream_image(request: Request) -> Response:
        slug = request.path_params["slug"]
        target = _safe_transcript_dir(base_dir, slug)
        if target is None:
            return JSONResponse({"error": "Invalid transcript slug"}, status_code=400)
        if not target.is_dir():
            return JSONResponse({"error": "Transcript not found"}, status_code=404)
        image_path = _find_image_file(target)
        if image_path is None:
            return JSONResponse({"error": "Image file not found"}, status_code=404)
        guessed, _ = mimetypes.guess_type(str(image_path))
        media_type = guessed or _IMAGE_MIME_FALLBACKS.get(
            image_path.suffix.lower(),
            "image/png",
        )
        return FileResponse(image_path, media_type=media_type)

    async def stream_gallery_image(request: Request) -> Response:
        slug = request.path_params["slug"]
        filename = request.path_params["filename"]
        if not filename or not _SAFE_SLUG_RE.match(filename):
            return JSONResponse({"error": "Invalid image filename"}, status_code=400)
        target = _safe_transcript_dir(base_dir, slug)
        if target is None or not target.is_dir():
            return JSONResponse({"error": "Transcript not found"}, status_code=404)
        img_path = (target / "images" / filename).resolve()
        if (target / "images").resolve() not in img_path.parents or not img_path.is_file():
            return JSONResponse({"error": "Image file not found"}, status_code=404)
        guessed, _ = mimetypes.guess_type(str(img_path))
        media_type = guessed or _IMAGE_MIME_FALLBACKS.get(
            img_path.suffix.lower(),
            "image/png",
        )
        return FileResponse(img_path, media_type=media_type)

    async def download_transcript(request: Request) -> Response:
        slug = request.path_params["slug"]
        fmt = request.path_params["fmt"].lower()
        if fmt not in _SUPPORTED_FORMATS:
            return JSONResponse({"error": "Unsupported format"}, status_code=400)
        target = _safe_transcript_dir(base_dir, slug)
        if target is None:
            return JSONResponse({"error": "Invalid transcript slug"}, status_code=400)
        file_path = target / f"transcript.{fmt}"
        if not file_path.exists():
            return JSONResponse({"error": "File not found"}, status_code=404)
        return FileResponse(
            file_path,
            filename=f"{slug}.{fmt}",
            media_type="application/octet-stream",
        )

    async def delete_transcript(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        target = _safe_transcript_dir(base_dir, slug)
        if target is None or not target.is_dir():
            return JSONResponse({"error": "Transcript not found"}, status_code=404)
        shutil.rmtree(target)
        with org_lock:
            org = _load_org(org_path)
            changed = False
            if slug in org["pinned"]:
                org["pinned"] = [s for s in org["pinned"] if s != slug]
                changed = True
            if slug in org["assignments"]:
                org["assignments"].pop(slug, None)
                changed = True
            if changed:
                _save_org(org_path, org)
        return JSONResponse({"deleted": slug})

    async def create_folder(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
        if not isinstance(body, dict) or not isinstance(body.get("name"), str):
            return JSONResponse({"error": "Folder name must be a non-empty string."}, status_code=400)
        name = re.sub(r"[\r\n]+", " ", body["name"]).strip()
        if not name:
            return JSONResponse({"error": "Folder name cannot be empty."}, status_code=400)
        if len(name) > 80:
            return JSONResponse({"error": "Folder name must be 80 characters or fewer."}, status_code=400)

        folder = {
            "id": f"fld-{uuid.uuid4().hex[:8]}",
            "name": name,
            "collapsed": False,
        }
        with org_lock:
            org = _load_org(org_path)
            org["folders"].append(folder)
            _save_org(org_path, org)
            folders = list(org["folders"])
        return JSONResponse({"folder": folder, "folders": folders}, status_code=201)

    async def update_folder(request: Request) -> JSONResponse:
        folder_id = request.path_params["folder_id"]
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body."}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "Request body must be a JSON object."}, status_code=400)

        has_name = "name" in body
        has_collapsed = "collapsed" in body
        if not (has_name or has_collapsed):
            return JSONResponse({"error": "Provide name and/or collapsed."}, status_code=400)

        new_name: str | None = None
        if has_name:
            if not isinstance(body.get("name"), str):
                return JSONResponse({"error": "Folder name must be a non-empty string."}, status_code=400)
            new_name = re.sub(r"[\r\n]+", " ", body["name"]).strip()
            if not new_name:
                return JSONResponse({"error": "Folder name cannot be empty."}, status_code=400)
            if len(new_name) > 80:
                return JSONResponse({"error": "Folder name must be 80 characters or fewer."}, status_code=400)

        if has_collapsed and not isinstance(body.get("collapsed"), bool):
            return JSONResponse({"error": "collapsed must be a boolean."}, status_code=400)

        with org_lock:
            org = _load_org(org_path)
            target_folder = next((f for f in org["folders"] if f["id"] == folder_id), None)
            if target_folder is None:
                return JSONResponse({"error": "Folder not found"}, status_code=404)
            if has_name and new_name is not None:
                target_folder["name"] = new_name
            if has_collapsed:
                target_folder["collapsed"] = bool(body["collapsed"])
            _save_org(org_path, org)
            folders = list(org["folders"])
            updated = dict(target_folder)
        return JSONResponse({"folder": updated, "folders": folders})

    async def delete_folder(request: Request) -> JSONResponse:
        folder_id = request.path_params["folder_id"]
        with org_lock:
            org = _load_org(org_path)
            before_count = len(org["folders"])
            org["folders"] = [f for f in org["folders"] if f["id"] != folder_id]
            if len(org["folders"]) == before_count:
                return JSONResponse({"error": "Folder not found"}, status_code=404)
            org["assignments"] = {
                slug: fid for slug, fid in org["assignments"].items() if fid != folder_id
            }
            _save_org(org_path, org)
            folders = list(org["folders"])
        return JSONResponse({"deleted": folder_id, "folders": folders})

    async def get_transcript_skills(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        target = _safe_transcript_dir(base_dir, slug)
        if target is None or not target.is_dir():
            return JSONResponse({"error": "Transcript not found"}, status_code=404)

        manifest_path = target / "skills" / "skills.json"
        if manifest_path.exists():
            try:
                return JSONResponse(json.loads(manifest_path.read_text(encoding="utf-8")))
            except Exception:
                pass

        if request.query_params.get("generate", "").lower() in {"1", "true", "yes"}:
            try:
                max_skills = int(request.query_params.get("max_skills") or 8)
                min_words = int(request.query_params.get("min_words") or 110)
            except ValueError:
                return JSONResponse({"error": "Invalid max_skills or min_words"}, status_code=400)
            try:
                res = load_transcript_result(target)
                bundle = await asyncio.to_thread(
                    extract_skills,
                    res,
                    max_skills=max_skills,
                    min_words_per_skill=min_words,
                    memory_path=naming_memory_path,
                )
                write_skill_bundle(bundle, target / "skills")
                return JSONResponse(bundle.to_dict())
            except Exception as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)

        return JSONResponse({"skill_count": 0, "skills": [], "index_markdown": ""})

    async def generate_transcript_skills(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        target = _safe_transcript_dir(base_dir, slug)
        if target is None or not target.is_dir():
            return JSONResponse({"error": "Transcript not found"}, status_code=404)

        max_skills = 8
        min_words = 110
        try:
            raw_body = await request.body()
            if raw_body:
                body = json.loads(raw_body)
                if "max_skills" in body:
                    max_skills = int(body["max_skills"])
                if "min_words_per_skill" in body:
                    min_words = int(body["min_words_per_skill"])
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

        try:
            res = load_transcript_result(target)
            bundle = await asyncio.to_thread(
                extract_skills,
                res,
                max_skills=max(0, max_skills),
                min_words_per_skill=max(15, min_words),
                memory_path=naming_memory_path,
            )
            write_skill_bundle(bundle, target / "skills")
            return JSONResponse(bundle.to_dict())
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def rename_transcript_skill(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        try:
            idx = int(request.path_params["idx"])
        except ValueError:
            return JSONResponse({"error": "Invalid skill index"}, status_code=400)

        target = _safe_transcript_dir(base_dir, slug)
        if target is None or not target.is_dir():
            return JSONResponse({"error": "Transcript not found"}, status_code=404)

        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body"}, status_code=400)

        if not isinstance(body, dict):
            return JSONResponse({"error": "JSON object expected"}, status_code=400)

        bundle = load_skill_bundle(target / "skills")
        if bundle is None:
            res = load_transcript_result(target)
            bundle = await asyncio.to_thread(extract_skills, res, max_skills=0)

        try:
            updated_sk = rename_skill_in_bundle(
                bundle,
                idx,
                title=body.get("title") if isinstance(body.get("title"), str) else None,
                slug=body.get("slug") if isinstance(body.get("slug"), str) else None,
                filename=body.get("filename") if isinstance(body.get("filename"), str) else None,
            )
            write_skill_bundle(bundle, target / "skills")
            record_naming_memory(
                naming_memory_path,
                keywords=updated_sk.keywords,
                title=updated_sk.title,
                slug=updated_sk.slug,
                filename=updated_sk.filename,
            )
            return JSONResponse(bundle.to_dict())
        except IndexError:
            return JSONResponse({"error": "Skill not found"}, status_code=404)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def auto_name_transcript_skills(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        target = _safe_transcript_dir(base_dir, slug)
        if target is None or not target.is_dir():
            return JSONResponse({"error": "Transcript not found"}, status_code=404)

        max_skills = 0
        try:
            raw_body = await request.body()
            if raw_body:
                body = json.loads(raw_body)
                if "max_skills" in body:
                    max_skills = int(body["max_skills"])
        except Exception:
            pass

        try:
            res = load_transcript_result(target)
            bundle = await asyncio.to_thread(
                extract_skills,
                res,
                max_skills=max(0, max_skills),
                memory_path=naming_memory_path,
            )
            write_skill_bundle(bundle, target / "skills")
            return JSONResponse(bundle.to_dict())
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def download_single_skill(request: Request) -> Response:
        slug = request.path_params["slug"]
        try:
            idx = int(request.path_params["idx"])
        except ValueError:
            return JSONResponse({"error": "Invalid skill index"}, status_code=400)

        target = _safe_transcript_dir(base_dir, slug)
        if target is None or not target.is_dir():
            return JSONResponse({"error": "Transcript not found"}, status_code=404)

        bundle = load_skill_bundle(target / "skills")
        if bundle is None:
            res = load_transcript_result(target)
            bundle = await asyncio.to_thread(extract_skills, res, max_skills=0)
            write_skill_bundle(bundle, target / "skills")

        if idx < 0 or idx >= len(bundle.skills):
            return JSONResponse({"error": "Skill not found"}, status_code=404)

        sk = bundle.skills[idx]
        fname = sanitize_skill_filename(sk.filename or "SKILL.md")
        download_name = fname if fname != "SKILL.md" else f"{sk.slug}.md"
        return Response(
            content=sk.markdown.encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{download_name}"',
            },
        )

    async def download_transcript_skills(request: Request) -> Response:
        slug = request.path_params["slug"]
        target = _safe_transcript_dir(base_dir, slug)
        if target is None or not target.is_dir():
            return JSONResponse({"error": "Transcript not found"}, status_code=404)

        try:
            bundle = load_skill_bundle(target / "skills")
            if bundle is None:
                res = load_transcript_result(target)
                bundle = await asyncio.to_thread(extract_skills, res, max_skills=0)
                write_skill_bundle(bundle, target / "skills")
            archive = build_skill_bundle_zip(bundle)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

        return Response(
            content=archive,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{slug}-skills.zip"',
            },
        )

    async def inspect_source(request: Request) -> JSONResponse:
        body = await request.json()
        source = (body.get("source") or "").strip()
        if not source:
            return JSONResponse({"error": "Source URL or file path is required."}, status_code=400)
        try:
            meta = await asyncio.to_thread(get_video_metadata, source)
            data = meta.to_dict()
            data["duration_formatted"] = (
                format_timestamp(meta.duration_seconds)
                if meta.duration_seconds is not None
                else None
            )
            return JSONResponse(data)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    def _run_job(
        job: JobState,
        source: str,
        *,
        mode: str,
        model_size: str,
        language: str | None,
        allow_auto_captions: bool,
        device: str,
        batch_size: int,
        initial_prompt: str | None = None,
        image_sources: list[str] | None = None,
        cleanup_dir: Path | None = None,
        override_title: str | None = None,
    ) -> None:
        job.status = "running"
        job.stage = "Starting"
        job.progress = 4
        job.publish("state", job.snapshot())
        audio_staging_dir = Path(tempfile.mkdtemp(prefix="vt-keep-audio-"))

        def on_log(msg: str) -> None:
            job.logs.append(msg)
            stage, progress = _infer_stage_and_progress(msg, job.progress)
            if stage:
                job.stage = stage
            job.progress = progress
            job.publish(
                "log",
                {
                    "message": msg,
                    "stage": job.stage,
                    "progress": job.progress,
                    "speed_x": job.speed_x,
                    "eta_seconds": job.eta_seconds,
                },
            )

        def on_progress(info: dict[str, Any]) -> None:
            pct = int(info.get("percent", 0))
            job.progress = max(job.progress, min(96, 36 + int(pct * 0.60)))
            job.speed_x = info.get("speed_x")
            job.eta_seconds = info.get("eta_seconds")
            job.stage = f"Transcribing ({pct}%)"
            job.publish(
                "progress",
                {
                    "stage": job.stage,
                    "progress": job.progress,
                    "whisper_percent": pct,
                    "speed_x": job.speed_x,
                    "eta_seconds": job.eta_seconds,
                    "segment_count": info.get("segment_count"),
                },
            )

        def on_segment(seg: TranscriptSegment) -> None:
            item = {
                "start": round(seg.start, 2),
                "ts": format_timestamp(seg.start),
                "text": seg.text,
            }
            job.live_segments.append(item)
            job.publish("segment", {"segment": item})

        try:
            if image_sources:
                result = extract_text_from_images(
                    image_sources,
                    language=language or None,
                    title=override_title,
                    keep_image_dir=audio_staging_dir,
                    log=on_log,
                )
            else:
                result = transcribe_video(
                    source,
                    mode=mode,
                    model_size=model_size,
                    language=language or None,
                    allow_auto_captions=allow_auto_captions,
                    device=device,
                    batch_size=batch_size,
                    initial_prompt=initial_prompt,
                    keep_audio_dir=audio_staging_dir,
                    log=on_log,
                    on_progress=on_progress,
                    on_segment=on_segment,
                    cancel_event=job.cancel_event,
                )
            if override_title:
                result.metadata.title = override_title

            slug = slugify(result.metadata.title)
            vid = result.metadata.video_id
            vid_suffix = f"-{vid}" if vid and slugify(vid) != slug else ""
            folder_name = f"{slug}{vid_suffix}"
            out_dir = base_dir / folder_name
            is_img = (result.metadata.extractor or "").lower() == "image-ocr"
            out_formats = ["md", "txt", "json"] if is_img else list(_ALL_FORMATS)
            write_outputs(result, out_dir, out_formats)

            staged_audio = _find_audio_file(audio_staging_dir)
            if staged_audio is not None:
                old_audio = _find_audio_file(out_dir)
                if old_audio is not None and old_audio.name != staged_audio.name:
                    old_audio.unlink(missing_ok=True)
                shutil.move(str(staged_audio), str(out_dir / staged_audio.name))

            staged_gallery = audio_staging_dir / "images"
            if staged_gallery.is_dir():
                dest_gallery = out_dir / "images"
                if dest_gallery.exists():
                    shutil.rmtree(dest_gallery, ignore_errors=True)
                shutil.move(str(staged_gallery), str(dest_gallery))

            staged_image = _find_image_file(audio_staging_dir)
            if staged_image is not None:
                old_img = _find_image_file(out_dir)
                if old_img is not None and old_img.parent == out_dir and old_img.name != staged_image.name:
                    old_img.unlink(missing_ok=True)
                shutil.move(str(staged_image), str(out_dir / staged_image.name))

            saved_audio = _find_audio_file(out_dir)
            saved_image = _find_image_file(out_dir)
            gallery_names = _list_image_gallery(out_dir)
            if (out_dir / "images").is_dir() and gallery_names:
                saved_image_urls = [f"/api/transcripts/{folder_name}/images/{name}" for name in gallery_names]
            elif saved_image:
                saved_image_urls = [f"/api/transcripts/{folder_name}/image"]
            else:
                saved_image_urls = []

            job.slug = folder_name
            job.status = "completed"
            job.stage = "Completed"
            job.progress = 100
            job.eta_seconds = 0
            job.finished_at = time.time()
            job.logs.append(f"Saved output to {out_dir}")
            job.publish(
                "complete",
                {
                    **job.snapshot(),
                    "transcript": {
                        "slug": folder_name,
                        "metadata": {
                            **result.metadata.to_dict(),
                            "duration_formatted": (
                                format_timestamp(result.metadata.duration_seconds)
                                if result.metadata.duration_seconds is not None and not is_img
                                else None
                            ),
                        },
                        "method": result.method,
                        "model": result.model,
                        "language": result.language,
                        "segment_count": len(result.segments),
                        "word_count": len(result.full_text.split()),
                        "segments": [s.to_dict() for s in result.segments],
                        "has_audio": bool(saved_audio),
                        "audio_url": f"/api/transcripts/{folder_name}/audio" if saved_audio else None,
                        "has_image": bool(saved_image),
                        "image_url": saved_image_urls[0] if saved_image_urls else None,
                        "image_urls": saved_image_urls,
                        "image_count": len(saved_image_urls),
                        "source_kind": "image" if is_img or saved_image else "video",
                        "formats": {
                            "md": render_markdown(result),
                            "txt": render_text(result),
                            "srt": "" if is_img else render_srt(result),
                            "vtt": "" if is_img else render_vtt(result),
                            "json": render_json(result),
                        },
                        "available_formats": out_formats,
                    },
                },
            )
        except TranscriptionCancelled:
            job.status = "cancelled"
            job.stage = "Cancelled"
            job.finished_at = time.time()
            job.logs.append("Transcription cancelled by user.")
            job.publish("cancelled", job.snapshot())
        except Exception as exc:
            job.status = "error"
            job.stage = "Failed"
            job.error = str(exc)
            job.finished_at = time.time()
            job.logs.append(f"Error: {exc}")
            job.publish("error", job.snapshot())
        finally:
            if audio_staging_dir.exists():
                shutil.rmtree(audio_staging_dir, ignore_errors=True)
            if cleanup_dir and cleanup_dir.exists():
                shutil.rmtree(cleanup_dir, ignore_errors=True)

    async def create_job(request: Request) -> JSONResponse:
        content_type = request.headers.get("content-type", "")
        cleanup_dir: Path | None = None
        override_title: str | None = None
        image_sources: list[str] | None = None

        if "multipart/form-data" in content_type:
            form = await request.form(max_files=100_000, max_fields=100_000)
            uploads = [u for u in form.getlist("files") if hasattr(u, "read")]
            if not uploads:
                uploads = [u for u in form.getlist("file") if hasattr(u, "read")]
            if not uploads:
                return JSONResponse({"error": "No media or image file uploaded."}, status_code=400)

            custom_title = str(form.get("title") or "").strip() or None
            cleanup_dir = Path(tempfile.mkdtemp(prefix="vt-upload-"))
            saved_paths: list[Path] = []
            for idx, upload in enumerate(uploads):
                filename = getattr(upload, "filename", None) or f"upload-{idx + 1}.bin"
                safe_name = Path(filename).name
                if (cleanup_dir / safe_name).exists():
                    safe_name = f"{Path(safe_name).stem}-{idx + 1}{Path(safe_name).suffix}"
                dest = cleanup_dir / safe_name
                data = await upload.read()
                if data:
                    dest.write_bytes(data)
                    saved_paths.append(dest)

            if not saved_paths:
                shutil.rmtree(cleanup_dir, ignore_errors=True)
                return JSONResponse({"error": "Uploaded file is empty."}, status_code=400)

            all_images = all(
                p.suffix.lower() in IMAGE_EXTENSIONS
                or str(getattr(uploads[i], "content_type", "")).startswith("image/")
                for i, p in enumerate(saved_paths)
            )
            if all_images:
                image_sources = [str(p) for p in saved_paths]
                source = image_sources[0]
                source_label = (
                    custom_title
                    or (
                        saved_paths[0].name
                        if len(saved_paths) == 1
                        else f"{saved_paths[0].name} (+{len(saved_paths) - 1} images)"
                    )
                )
                override_title = (
                    custom_title
                    or (
                        saved_paths[0].stem
                        if len(saved_paths) == 1
                        else f"{saved_paths[0].stem} (+{len(saved_paths) - 1} more)"
                    )
                )
                mode = "auto"
                model_size = "ocr"
            else:
                source = str(saved_paths[0])
                source_label = custom_title or saved_paths[0].name
                override_title = custom_title or saved_paths[0].stem
                mode = str(form.get("mode") or "whisper")
                if mode == "captions":
                    mode = "whisper"
                model_size = str(form.get("model") or "turbo")

            language = str(form.get("language") or "").strip() or None
            allow_auto_captions = str(form.get("allow_auto_captions", "true")).lower() != "false"
            device = str(form.get("device") or "auto")
            batch_size = int(form.get("batch_size") or 8)
            initial_prompt = str(form.get("initial_prompt") or "").strip() or None
        else:
            body = await request.json()
            raw_sources = body.get("sources")
            custom_title = str(body.get("title") or "").strip() or None
            if isinstance(raw_sources, list) and raw_sources:
                cleaned_sources = [str(s).strip() for s in raw_sources if str(s).strip()]
                if not cleaned_sources:
                    return JSONResponse({"error": "Sources list is empty."}, status_code=400)
                image_sources = cleaned_sources
                source = cleaned_sources[0]
                source_label = custom_title or f"{len(cleaned_sources)} images"
                override_title = custom_title
            else:
                source = str(body.get("source") or "").strip()
                if not source:
                    return JSONResponse(
                        {"error": "Please enter a video URL, image URL(s), or local file path."},
                        status_code=400,
                    )
                # Support multiple space/comma/newline-separated image URLs in the single URL bar
                multi_parts = [p.strip() for p in re.split(r"[\s,]+", source) if p.strip()]
                if len(multi_parts) > 1 and all(is_image_source(p) for p in multi_parts):
                    image_sources = multi_parts
                    source = multi_parts[0]
                    source_label = custom_title or f"{len(multi_parts)} images"
                    override_title = custom_title
                else:
                    source_label = custom_title or source
                    override_title = custom_title
                    if is_image_source(source):
                        image_sources = [source]
            mode = str(body.get("mode") or "auto")
            model_size = "ocr" if image_sources else str(body.get("model") or "turbo")
            language = str(body.get("language") or "").strip() or None
            allow_auto_captions = bool(body.get("allow_auto_captions", True))
            device = str(body.get("device") or "auto")
            batch_size = int(body.get("batch_size") or 8)
            initial_prompt = str(body.get("initial_prompt") or "").strip() or None

        if mode not in {"auto", "captions", "whisper"}:
            if cleanup_dir:
                shutil.rmtree(cleanup_dir, ignore_errors=True)
            return JSONResponse({"error": f"Invalid mode: {mode}"}, status_code=400)

        job_id = uuid.uuid4().hex[:12]
        job = JobState(id=job_id, source_label=source_label, mode=mode, model=model_size)
        with jobs_lock:
            jobs[job_id] = job

        job_kwargs = {
            "mode": mode,
            "model_size": model_size,
            "language": language,
            "allow_auto_captions": allow_auto_captions,
            "device": device,
            "batch_size": max(1, min(batch_size, 32)),
            "initial_prompt": initial_prompt,
            "image_sources": image_sources,
            "cleanup_dir": cleanup_dir,
            "override_title": override_title,
        }

        if is_serverless:
            await asyncio.to_thread(_run_job, job, source, **job_kwargs)
            if job.status == "error":
                return JSONResponse(
                    {"error": job.error or "Transcription failed.", "job_id": job_id, "job": job.snapshot()},
                    status_code=400,
                )
            item = _read_saved_transcript(base_dir, job.slug) if job.slug else None
            return JSONResponse(
                {
                    "job_id": job_id,
                    "status": job.status,
                    "slug": job.slug,
                    "job": job.snapshot(),
                    "transcript": item,
                },
                status_code=200,
            )

        worker = threading.Thread(
            target=_run_job,
            args=(job, source),
            kwargs=job_kwargs,
            daemon=True,
        )
        worker.start()
        return JSONResponse({"job_id": job_id, "job": job.snapshot()}, status_code=202)

    async def get_job(request: Request) -> JSONResponse:
        job_id = request.path_params["job_id"]
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            return JSONResponse({"error": "Job not found"}, status_code=404)
        return JSONResponse(job.snapshot())

    async def cancel_job(request: Request) -> JSONResponse:
        job_id = request.path_params["job_id"]
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            return JSONResponse({"error": "Job not found"}, status_code=404)
        if job.status in {"completed", "cancelled", "error"}:
            return JSONResponse(job.snapshot())
        job.cancel_event.set()
        job.stage = "Cancelling…"
        job.logs.append("Cancellation requested...")
        job.publish("log", {"message": "Cancellation requested...", "stage": job.stage, "progress": job.progress})
        return JSONResponse(job.snapshot())

    async def job_events(request: Request) -> Response:
        job_id = request.path_params["job_id"]
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            return JSONResponse({"error": "Job not found"}, status_code=404)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        job.subscribers.append((loop, queue))

        async def event_stream():
            try:
                yield f"data: {json.dumps({'type': 'state', **job.snapshot()})}\n\n"
                if job.status in {"completed", "cancelled", "error"}:
                    if job.status == "completed" and job.slug:
                        item = _read_saved_transcript(base_dir, job.slug)
                        yield f"data: {json.dumps({'type': 'complete', **job.snapshot(), 'transcript': item})}\n\n"
                    return

                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(event)}\n\n"
                        if event.get("type") in {"complete", "cancelled", "error"}:
                            break
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                try:
                    job.subscribers.remove((loop, queue))
                except ValueError:
                    pass

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    _CORS_HEADERS = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type, Authorization, Mcp-Session-Id, Accept",
    }

    async def api_v1_transcribe(request: Request) -> Response:
        """One-shot synchronous REST endpoint for agents/software: returns txt, json, md, and skills immediately."""
        if request.method == "OPTIONS":
            return Response(status_code=204, headers=_CORS_HEADERS)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body."}, status_code=400, headers=_CORS_HEADERS)
        if not isinstance(body, dict) or not str(body.get("source") or "").strip():
            return JSONResponse(
                {"error": "Field 'source' (video URL, Instagram Reel URL, or file path) is required."},
                status_code=400,
                headers=_CORS_HEADERS,
            )
        from .mcp_server import transcribe_and_extract_skills

        try:
            payload = await asyncio.to_thread(
                transcribe_and_extract_skills,
                source=str(body["source"]).strip(),
                mode=str(body.get("mode") or "auto"),
                model_size=str(body.get("model_size") or body.get("model") or "turbo"),
                language=body.get("language") or None,
                allow_auto_captions=bool(body.get("allow_auto_captions", True)),
                formats=body.get("formats") or ["txt", "json", "md"],
                include_skills=bool(body.get("include_skills", True)),
                max_skills=int(body.get("max_skills") or 0),
                min_words_per_skill=int(body.get("min_words_per_skill") or 110),
                save_to_library=bool(body.get("save_to_library", True)),
                initial_prompt=body.get("initial_prompt") or None,
            )
            return JSONResponse(payload, headers=_CORS_HEADERS)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400, headers=_CORS_HEADERS)

    async def mcp_http_endpoint(request: Request) -> Response:
        """Stateless Streamable HTTP MCP JSON-RPC 2.0 endpoint (/mcp) for remote agents & software."""
        if request.method == "OPTIONS":
            return Response(status_code=204, headers=_CORS_HEADERS)

        from .mcp_server import MCP_TOOL_DEFINITIONS, dispatch_mcp_tool

        if request.method == "GET":
            return JSONResponse(
                {
                    "name": "video-transcriber",
                    "version": "0.2.0",
                    "protocol": "mcp-streamable-http",
                    "endpoint": "/mcp",
                    "rest_endpoint": "/api/v1/transcribe",
                    "tools": [t["name"] for t in MCP_TOOL_DEFINITIONS],
                },
                headers=_CORS_HEADERS,
            )

        try:
            rpc = await request.json()
        except Exception:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                status_code=400,
                headers=_CORS_HEADERS,
            )

        if not isinstance(rpc, dict):
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}},
                status_code=400,
                headers=_CORS_HEADERS,
            )

        req_id = rpc.get("id")
        method = str(rpc.get("method") or "")
        params = rpc.get("params") if isinstance(rpc.get("params"), dict) else {}

        if method == "notifications/initialized" or (method.startswith("notifications/") and req_id is None):
            return Response(status_code=202, headers=_CORS_HEADERS)

        if method == "initialize":
            client_proto = str(params.get("protocolVersion") or "2025-03-26")
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": client_proto,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": "video-transcriber", "version": "0.2.0"},
                        "instructions": (
                            "Use transcribe_and_extract_skills to transcribe any YouTube URL, Instagram Reel, "
                            "MP4, or media file and immediately receive txt, json, md, and context-named skill .md files."
                        ),
                    },
                },
                headers=_CORS_HEADERS,
            )

        if method == "ping":
            return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {}}, headers=_CORS_HEADERS)

        if method == "tools/list":
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": MCP_TOOL_DEFINITIONS},
                },
                headers=_CORS_HEADERS,
            )

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            try:
                tool_result = await asyncio.to_thread(
                    dispatch_mcp_tool,
                    tool_name,
                    tool_args,
                    default_transcripts_dir=base_dir,
                )
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(tool_result, ensure_ascii=False),
                                }
                            ],
                            "structuredContent": tool_result,
                            "isError": False,
                        },
                    },
                    headers=_CORS_HEADERS,
                )
            except KeyError:
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                    },
                    status_code=200,
                    headers=_CORS_HEADERS,
                )
            except Exception as exc:
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": f"Error: {exc}"}],
                            "isError": True,
                        },
                    },
                    status_code=200,
                    headers=_CORS_HEADERS,
                )

        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            },
            status_code=200,
            headers=_CORS_HEADERS,
        )

    async def api_scrape_webpage(request: Request) -> Response:
        """Server-only Context.dev Scrape endpoint: webpage/article/PDF -> Markdown + deterministic Skills."""
        if request.method == "OPTIONS":
            return Response(status_code=204, headers=_CORS_HEADERS)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "Invalid JSON body."}, status_code=400, headers=_CORS_HEADERS)
        if not isinstance(body, dict) or not str(body.get("url") or "").strip():
            return JSONResponse(
                {"error": "Field 'url' (public http/https webpage or PDF URL) is required."},
                status_code=400,
                headers=_CORS_HEADERS,
            )

        url = str(body["url"]).strip()
        main_content_only = bool(body.get("main_content_only", True))
        include_skills = bool(body.get("include_skills", True))
        save_to_library = bool(body.get("save_to_library", True))
        try:
            max_skills = int(body.get("max_skills") or 0)
            start_page = int(body["start_page"]) if body.get("start_page") is not None else None
            end_page = int(body["end_page"]) if body.get("end_page") is not None else None
        except (TypeError, ValueError):
            return JSONResponse(
                {"error": "max_skills, start_page, and end_page must be integers."},
                status_code=400,
                headers=_CORS_HEADERS,
            )

        try:
            result = await asyncio.to_thread(
                scrape_webpage_or_pdf,
                url,
                main_content_only=main_content_only,
                start_page=start_page,
                end_page=end_page,
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400, headers=_CORS_HEADERS)
        except ContextDevError as exc:
            status = exc.status_code if exc.status_code in {400, 401, 403, 404, 408, 422, 429, 502, 503, 504} else 502
            return JSONResponse(
                {
                    "error": str(exc),
                    "error_code": exc.error_code,
                    "request_id": exc.request_id,
                },
                status_code=status,
                headers=_CORS_HEADERS,
            )

        folder_name = slugify(result.metadata.title or "webpage")
        out_dir = base_dir / folder_name
        if save_to_library:
            write_outputs(result, out_dir, ("md", "txt", "json"))

        skills_payload: list[dict[str, Any]] = []
        index_markdown = ""
        if include_skills:
            bundle = await asyncio.to_thread(
                extract_skills,
                result,
                max_skills=max_skills,
                memory_path=naming_memory_path,
            )
            if save_to_library:
                write_skill_bundle(bundle, out_dir / "skills")
            index_markdown = bundle.index_markdown
            skills_payload = [
                {
                    "slug": sk.slug,
                    "filename": sk.filename,
                    "title": sk.title,
                    "description": sk.description,
                    "word_count": sk.word_count,
                    "keywords": sk.keywords,
                    "markdown": sk.markdown,
                }
                for sk in bundle.skills
            ]

        return JSONResponse(
            {
                "slug": folder_name,
                "metadata": result.metadata.to_dict(),
                "method": result.method,
                "word_count": len(result.full_text.split()),
                "markdown": render_markdown(result),
                "txt": render_text(result),
                "json": json.loads(render_json(result)),
                "skill_count": len(skills_payload),
                "index_markdown": index_markdown,
                "skills": skills_payload,
            },
            headers=_CORS_HEADERS,
        )

    routes = [
        Route("/", index, methods=["GET"]),
        Route("/mcp", mcp_http_endpoint, methods=["GET", "POST", "OPTIONS"]),
        Route("/api/v1/transcribe", api_v1_transcribe, methods=["POST", "OPTIONS"]),
        Route("/api/scrape", api_scrape_webpage, methods=["POST", "OPTIONS"]),
        Route("/login", login_page, methods=["GET"]),
        Route("/api/auth/login", auth_login, methods=["POST"]),
        Route("/api/auth/logout", auth_logout, methods=["POST"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/capabilities", capabilities, methods=["GET"]),
        Route("/api/search", search_transcripts, methods=["GET"]),
        Route("/api/transcripts", list_transcripts, methods=["GET"]),
        Route("/api/folders", create_folder, methods=["POST"]),
        Route("/api/folders/{folder_id}", update_folder, methods=["PATCH"]),
        Route("/api/folders/{folder_id}", delete_folder, methods=["DELETE"]),
        Route("/api/transcripts/{slug}", get_transcript, methods=["GET"]),
        Route("/api/transcripts/{slug}", rename_transcript, methods=["PATCH"]),
        Route("/api/transcripts/{slug}", delete_transcript, methods=["DELETE"]),
        Route("/api/transcripts/{slug}/audio", stream_audio, methods=["GET"]),
        Route("/api/transcripts/{slug}/image", stream_image, methods=["GET"]),
        Route("/api/transcripts/{slug}/images/{filename}", stream_gallery_image, methods=["GET"]),
        Route("/api/transcripts/{slug}/download/{fmt}", download_transcript, methods=["GET"]),
        Route("/api/transcripts/{slug}/skills", get_transcript_skills, methods=["GET"]),
        Route("/api/transcripts/{slug}/skills", generate_transcript_skills, methods=["POST"]),
        Route("/api/transcripts/{slug}/skills/auto-name", auto_name_transcript_skills, methods=["POST"]),
        Route("/api/transcripts/{slug}/skills/download", download_transcript_skills, methods=["GET"]),
        Route("/api/transcripts/{slug}/skills/{idx:int}", rename_transcript_skill, methods=["PATCH"]),
        Route("/api/transcripts/{slug}/skills/{idx:int}/download", download_single_skill, methods=["GET"]),
        Route("/api/inspect", inspect_source, methods=["POST"]),
        Route("/api/jobs", create_job, methods=["POST"]),
        Route("/api/jobs/{job_id}", get_job, methods=["GET"]),
        Route("/api/jobs/{job_id}/cancel", cancel_job, methods=["POST"]),
        Route("/api/jobs/{job_id}/events", job_events, methods=["GET"]),
    ]
    middleware = [Middleware(_PasswordGateMiddleware)] if configured_password else []
    return Starlette(routes=routes, middleware=middleware)


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    default_host = os.environ.get("HOST", "127.0.0.1")
    default_port = int(os.environ.get("PORT", "8420"))

    parser = argparse.ArgumentParser(
        prog="video-transcriber-ui",
        description="Launch the local Video Transcriber web GUI.",
    )
    parser.add_argument(
        "--host",
        default=default_host,
        help="Host to bind to. Default: $HOST or 127.0.0.1.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=default_port,
        help="Port to listen on. Default: $PORT or 8420.",
    )
    parser.add_argument(
        "--transcripts-dir",
        type=Path,
        default=None,
        help="Directory where transcripts are stored. Defaults to $VT_TRANSCRIPTS_DIR or ./transcripts.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the UI in your default browser.",
    )
    args = parser.parse_args(argv)

    url = f"http://{args.host}:{args.port}"
    print(f"Video Transcriber UI running at {url}", flush=True)
    if args.open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    app = create_app(transcripts_dir=args.transcripts_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
