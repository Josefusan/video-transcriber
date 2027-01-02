from __future__ import annotations

import ipaddress
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from .models import TranscriptResult, TranscriptSegment, VideoMetadata

CONTEXT_DEV_SCRAPE_URL = "https://api.context.dev/v1/web/scrape"
DEFAULT_TIMEOUT_MS = 45_000


class ContextDevError(RuntimeError):
    """Structured error from the Context.dev Scrape API (never includes secrets)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.request_id = request_id


def _load_dotenv_key(var_name: str = "CONTEXT_DEV_API_KEY") -> str:
    """Read a server-only key from process env or a local gitignored .env file."""
    direct = (os.environ.get(var_name) or "").strip()
    if direct:
        return direct
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    seen: set[Path] = set()
    for env_path in candidates:
        resolved = env_path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            for raw_line in resolved.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                k, _, v = line.partition("=")
                if k.strip() == var_name:
                    val = v.strip().strip('"').strip("'").strip()
                    if val:
                        return val
        except OSError:
            continue
    return ""


def has_context_dev_key() -> bool:
    """Return True if CONTEXT_DEV_API_KEY is configured in the server environment or local .env."""
    return bool(_load_dotenv_key("CONTEXT_DEV_API_KEY"))


def _get_api_key() -> str:
    key = _load_dotenv_key("CONTEXT_DEV_API_KEY")
    if not key:
        raise ContextDevError(
            "CONTEXT_DEV_API_KEY is not configured on the server. "
            "Set CONTEXT_DEV_API_KEY in video-transcriber/.env (gitignored), "
            "Railway Variables, or Vercel Project Settings → Environment Variables.",
            status_code=503,
            error_code="MISSING_API_KEY",
        )
    return key


def validate_public_http_url(url: str) -> str:
    """Validate that url is a public http/https URL safe to pass to Context.dev Scrape."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("URL is required.")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("URL must be a valid http:// or https:// address.")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or host.endswith(".local"):
        raise ValueError("URL must point to a public internet host.")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("URL must point to a public internet host.")
    except ValueError as exc:
        if "public internet host" in str(exc):
            raise
    return cleaned


def _post_scrape(
    payload: dict[str, Any],
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> dict[str, Any]:
    """Call POST https://api.context.dev/v1/web/scrape with server-only Bearer auth."""
    api_key = _get_api_key()
    clamped_ms = max(5_000, min(int(timeout_ms), 300_000))
    req_payload = dict(payload)
    req_payload.setdefault(
        "timeoutOpts",
        {"milliseconds": clamped_ms, "behavior": "return-partial"},
    )
    client_timeout_s = max(15.0, (clamped_ms / 1000.0) + 15.0)

    try:
        resp = requests.post(
            CONTEXT_DEV_SCRAPE_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json=req_payload,
            timeout=client_timeout_s,
        )
    except requests.Timeout as exc:
        raise ContextDevError(
            "Context.dev Scrape timed out before returning a response.",
            status_code=504,
            error_code="REQUEST_TIMEOUT",
        ) from exc
    except requests.RequestException as exc:
        raise ContextDevError(
            f"Could not reach Context.dev Scrape API: {type(exc).__name__}",
            status_code=502,
            error_code="NETWORK_ERROR",
        ) from exc

    request_id = resp.headers.get("x-request-id") or resp.headers.get("request-id")
    data: dict[str, Any] = {}
    try:
        parsed = resp.json()
        if isinstance(parsed, dict):
            data = parsed
            request_id = str(data.get("request_id") or request_id or "") or None
    except Exception:
        data = {}

    if not resp.ok:
        err_obj = data.get("error") if isinstance(data.get("error"), dict) else {}
        err_code = str(
            data.get("error_code")
            or err_obj.get("code")
            or f"HTTP_{resp.status_code}"
        )
        err_msg = str(
            data.get("message")
            or err_obj.get("message")
            or f"Context.dev Scrape failed with HTTP {resp.status_code}."
        )
        if resp.status_code == 401:
            err_msg = f"Context.dev authentication failed ({err_code}). Verify CONTEXT_DEV_API_KEY."
        elif resp.status_code == 429:
            retry_after = resp.headers.get("Retry-After")
            hint = f" Retry after {retry_after}s." if retry_after else ""
            err_msg = f"Context.dev rate limit reached ({err_code}).{hint}"
        raise ContextDevError(
            err_msg,
            status_code=resp.status_code,
            error_code=err_code,
            request_id=request_id,
        )

    return data


def _markdown_to_segments(markdown_text: str) -> list[TranscriptSegment]:
    """Convert scraped Markdown into clean reading-order blocks compatible with skills.py."""
    cleaned = markdown_text.replace("\r\n", "\n").strip()
    if not cleaned:
        return []

    raw_blocks = re.split(r"\n{2,}", cleaned)
    segments: list[TranscriptSegment] = []
    cursor = 0.0
    for block in raw_blocks:
        text = block.strip()
        if not text:
            continue
        # Strip pure horizontal rules / empty formatting artifacts
        if re.fullmatch(r"[-*_]{3,}", text):
            continue
        words = len(text.split())
        dur = max(2.0, min(30.0, words * 0.35))
        segments.append(TranscriptSegment(start=round(cursor, 2), end=round(cursor + dur, 2), text=text))
        cursor += dur
    return segments


def _extract_markdown_title(markdown_text: str, fallback_url: str) -> str:
    for line in markdown_text.splitlines():
        s = line.strip()
        if s.startswith("# "):
            title = s[2:].strip()
            if title:
                return title[:160]
    parsed = urlparse(fallback_url)
    stem = Path(parsed.path).stem.replace("-", " ").replace("_", " ").strip()
    if stem:
        return stem[:140]
    return parsed.netloc or "Scraped Web Page"


def scrape_webpage_or_pdf(
    url: str,
    *,
    main_content_only: bool = True,
    start_page: int | None = None,
    end_page: int | None = None,
    pdf_ocr: str | None = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> TranscriptResult:
    """Scrape a public webpage, article, or PDF URL via Context.dev into a TranscriptResult."""
    safe_url = validate_public_http_url(url)
    is_pdf = urlparse(safe_url).path.lower().endswith(".pdf")

    shared_params: dict[str, Any] = {}
    if not is_pdf:
        shared_params["mainContentOnly"] = bool(main_content_only)

    pdf_opts: dict[str, Any] = {}
    if start_page is not None:
        if start_page < 1:
            raise ValueError("start_page must be >= 1.")
        pdf_opts["startPage"] = int(start_page)
    if end_page is not None:
        if end_page < 1 or (start_page is not None and end_page < start_page):
            raise ValueError("end_page must be >= start_page.")
        pdf_opts["endPage"] = int(end_page)
    if pdf_ocr:
        pdf_opts["ocr"] = str(pdf_ocr)
    if pdf_opts:
        shared_params["parsers"] = {"pdf": pdf_opts}

    req_body: dict[str, Any] = {
        "url": safe_url,
        "formats": {"markdown": True},
    }
    if shared_params:
        req_body["sharedParams"] = shared_params

    data = _post_scrape(req_body, timeout_ms=timeout_ms)
    md_obj = data.get("markdown") if isinstance(data.get("markdown"), dict) else {}

    # Official docs: retry once with sharedParams.parsers.pdf.ocr = "auto" if PDF_IMAGES_ONLY
    if not md_obj.get("success") and md_obj.get("error_code") == "PDF_IMAGES_ONLY" and not pdf_ocr:
        retry_pdf = dict(pdf_opts)
        retry_pdf["ocr"] = "auto"
        req_body.setdefault("sharedParams", {})["parsers"] = {"pdf": retry_pdf}
        data = _post_scrape(req_body, timeout_ms=timeout_ms)
        md_obj = data.get("markdown") if isinstance(data.get("markdown"), dict) else {}

    if not md_obj.get("success"):
        err_code = str(md_obj.get("error_code") or "SCRAPE_FAILED")
        err_msg = str(md_obj.get("message") or f"Context.dev could not extract Markdown ({err_code}).")
        raise ContextDevError(
            err_msg,
            status_code=502 if err_code != "NOT_FOUND" else 404,
            error_code=err_code,
            request_id=str(data.get("request_id") or "") or None,
        )

    md_text = str(md_obj.get("data") or "").strip()
    if not md_text:
        raise ContextDevError(
            "Context.dev returned empty Markdown for this URL.",
            status_code=422,
            error_code="EMPTY_CONTENT",
            request_id=str(data.get("request_id") or "") or None,
        )

    meta_obj = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    title = str(meta_obj.get("title") or "").strip() or _extract_markdown_title(md_text, safe_url)
    final_url = str(data.get("url") or safe_url)
    host = urlparse(final_url).netloc or "web"
    segments = _markdown_to_segments(md_text)
    if not segments:
        raise ContextDevError(
            "Context.dev returned no usable text blocks for this URL.",
            status_code=422,
            error_code="EMPTY_CONTENT",
        )

    metadata = VideoMetadata(
        source=safe_url,
        title=title,
        is_url=True,
        channel=host,
        duration_seconds=None,
        extractor="context-dev-pdf" if is_pdf else "context-dev-web",
        webpage_url=final_url,
    )
    return TranscriptResult(
        metadata=metadata,
        segments=segments,
        method="context-dev-scrape",
        language=str(meta_obj.get("language") or "en"),
        model=None,
    )


def scrape_instagram_post(url: str, *, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> dict[str, Any]:
    """Fetch Instagram Reel/post metadata + downloadable video_url via Context.dev pre-built parser."""
    safe_url = validate_public_http_url(url)
    data = _post_scrape(
        {
            "url": safe_url,
            "formats": {"parse": True},
            "parseParams": {
                "type": "prebuilt",
                "parser": "instagram-post",
            },
        },
        timeout_ms=timeout_ms,
    )
    parsed = data.get("parsed") if isinstance(data.get("parsed"), dict) else {}
    if not parsed.get("success") or not isinstance(parsed.get("data"), dict):
        err_code = str(parsed.get("error_code") or "PARSE_FAILED")
        err_msg = str(
            parsed.get("message")
            or f"Context.dev instagram-post parser failed ({err_code})."
        )
        raise ContextDevError(
            err_msg,
            status_code=404 if err_code == "NOT_FOUND" else 502,
            error_code=err_code,
            request_id=str(data.get("request_id") or "") or None,
        )

    post = parsed["data"]
    owner = post.get("owner") if isinstance(post.get("owner"), dict) else {}
    username = str(owner.get("username") or "").strip() or None
    caption = str(post.get("caption") or "").strip()
    shortcode = str(post.get("shortcode") or post.get("id") or "").strip() or None
    title = (caption.splitlines()[0][:110].strip() if caption else "") or (
        f"Instagram Reel by @{username}" if username else f"Instagram Reel {shortcode or ''}".strip()
    )
    dur_val = post.get("video_duration_seconds")
    return {
        "video_url": post.get("video_url"),
        "thumbnail_url": post.get("thumbnail_url"),
        "title": title,
        "channel": f"@{username}" if username else "Instagram",
        "duration_seconds": float(dur_val) if dur_val is not None else None,
        "video_id": shortcode,
        "webpage_url": post.get("url") or safe_url,
        "caption": caption,
        "post_type": post.get("type"),
    }


def scrape_tiktok_video(url: str, *, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> dict[str, Any]:
    """Fetch TikTok video metadata + cookie-free video_url via Context.dev pre-built parser."""
    safe_url = validate_public_http_url(url)
    data = _post_scrape(
        {
            "url": safe_url,
            "formats": {"parse": True},
            "parseParams": {
                "type": "prebuilt",
                "parser": "tiktok-video",
            },
        },
        timeout_ms=timeout_ms,
    )
    parsed = data.get("parsed") if isinstance(data.get("parsed"), dict) else {}
    if not parsed.get("success") or not isinstance(parsed.get("data"), dict):
        err_code = str(parsed.get("error_code") or "PARSE_FAILED")
        err_msg = str(
            parsed.get("message")
            or f"Context.dev tiktok-video parser failed ({err_code})."
        )
        raise ContextDevError(
            err_msg,
            status_code=404 if err_code == "NOT_FOUND" else 502,
            error_code=err_code,
            request_id=str(data.get("request_id") or "") or None,
        )

    post = parsed["data"]
    author = post.get("author") if isinstance(post.get("author"), dict) else {}
    username = str(author.get("username") or "").strip() or None
    caption = str(post.get("caption") or "").strip()
    vid_id = str(post.get("id") or "").strip() or None
    title = (caption.splitlines()[0][:110].strip() if caption else "") or (
        f"TikTok by @{username}" if username else f"TikTok {vid_id or ''}".strip()
    )
    dur_val = post.get("video_duration_seconds")
    return {
        "video_url": post.get("video_url"),
        "thumbnail_url": post.get("thumbnail_url"),
        "image_urls": post.get("image_urls") if isinstance(post.get("image_urls"), list) else [],
        "title": title,
        "channel": f"@{username}" if username else "TikTok",
        "duration_seconds": float(dur_val) if dur_val is not None else None,
        "video_id": vid_id,
        "webpage_url": post.get("url") or safe_url,
        "caption": caption,
        "post_type": post.get("type"),
    }


_YT_TS_LINE_RE = re.compile(
    r"^(?:[-*]\s*)?(?:\[)?(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\])?\s*[-–:|]?\s*(.+)$"
)


def _parse_youtube_markdown_transcript(markdown_text: str) -> list[TranscriptSegment]:
    """Parse timestamped transcript lines out of a Context.dev YouTube Markdown document."""
    lines = markdown_text.splitlines()
    raw_entries: list[tuple[float, str]] = []
    for line in lines:
        m = _YT_TS_LINE_RE.match(line.strip())
        if not m:
            continue
        hrs = int(m.group(1) or 0)
        mins = int(m.group(2))
        secs = int(m.group(3))
        txt = m.group(4).strip()
        if not txt:
            continue
        raw_entries.append((hrs * 3600.0 + mins * 60.0 + secs, txt))

    if len(raw_entries) < 2:
        return []

    segments: list[TranscriptSegment] = []
    for idx, (start, txt) in enumerate(raw_entries):
        if idx + 1 < len(raw_entries):
            end = max(start + 0.5, raw_entries[idx + 1][0])
        else:
            end = start + max(2.0, len(txt.split()) * 0.35)
        segments.append(TranscriptSegment(start=round(start, 2), end=round(end, 2), text=txt))
    return segments


def scrape_youtube_transcript(
    url: str,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> tuple[list[TranscriptSegment], str | None]:
    """Fetch available YouTube captions via Context.dev Scrape (returns ([], None) if no transcript)."""
    safe_url = validate_public_http_url(url)
    data = _post_scrape(
        {
            "url": safe_url,
            "formats": {"markdown": True},
        },
        timeout_ms=timeout_ms,
    )
    md_obj = data.get("markdown") if isinstance(data.get("markdown"), dict) else {}
    if not md_obj.get("success"):
        return [], None
    md_text = str(md_obj.get("data") or "")
    segments = _parse_youtube_markdown_transcript(md_text)
    meta_obj = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    lang = str(meta_obj.get("language") or "en") if segments else None
    return segments, lang
