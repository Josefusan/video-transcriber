from __future__ import annotations

import base64
import html
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import requests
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

_INSTAGRAM_HOSTS = {
    "instagram.com",
    "www.instagram.com",
    "m.instagram.com",
    "instagr.am",
    "www.instagr.am",
}

_INSTAGRAM_PATH_RE = re.compile(
    r"^/(?:[^/]+/)?(?:reels?|p|tv)/([A-Za-z0-9_-]{5,32})(?:/|$)",
    re.IGNORECASE,
)

_TWITTER_HOSTS = {
    "x.com",
    "www.x.com",
    "mobile.x.com",
    "twitter.com",
    "www.twitter.com",
    "mobile.twitter.com",
    "fxtwitter.com",
    "vxtwitter.com",
    "fixupx.com",
}

_TWITTER_PATH_RE = re.compile(r"^/(?:i/web|[^/]+)/status(?:es)?/(\d{10,25})(?:/|$)", re.IGNORECASE)

_TIKTOK_HOSTS = {
    "tiktok.com",
    "www.tiktok.com",
    "m.tiktok.com",
    "vm.tiktok.com",
    "vt.tiktok.com",
}

_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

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


def is_pdf_url(source: str) -> bool:
    if not is_url(source):
        return False
    return urlparse(source.strip()).path.lower().endswith(".pdf")


def is_tiktok_url(source: str) -> bool:
    if not is_url(source):
        return False
    host = urlparse(source.strip()).netloc.lower().split(":")[0]
    return host in _TIKTOK_HOSTS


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


def extract_instagram_shortcode(url: str) -> str | None:
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower().split(":")[0]
    if host not in _INSTAGRAM_HOSTS:
        return None
    m = _INSTAGRAM_PATH_RE.match(parsed.path or "")
    return m.group(1) if m else None


def is_instagram_url(url: str) -> bool:
    return extract_instagram_shortcode(url) is not None


def normalize_instagram_url(url: str) -> str:
    code = extract_instagram_shortcode(url)
    if not code:
        return url.strip()
    return f"https://www.instagram.com/reel/{code}/"


def extract_tweet_id(url: str) -> str | None:
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower().split(":")[0]
    if host not in _TWITTER_HOSTS:
        return None
    m = _TWITTER_PATH_RE.match(parsed.path or "")
    return m.group(1) if m else None


def is_twitter_url(url: str) -> bool:
    return extract_tweet_id(url) is not None


def normalize_twitter_url(url: str) -> str:
    tid = extract_tweet_id(url)
    if not tid:
        return url.strip()
    return f"https://x.com/i/status/{tid}"


def _extract_twitter_public_info(url: str) -> dict[str, Any] | None:
    """Cookie-free public fallback for X/Twitter video tweets via fxtwitter/vxtwitter APIs."""
    tid = extract_tweet_id(url)
    if not tid:
        return None

    headers = {"User-Agent": _BROWSER_UA, "Accept": "application/json"}

    # 1. api.fxtwitter.com
    try:
        resp = requests.get(f"https://api.fxtwitter.com/status/{tid}", headers=headers, timeout=15)
        if resp.ok:
            tweet = (resp.json() or {}).get("tweet") or {}
            media = tweet.get("media") or {}
            videos = media.get("videos") or []
            if videos and isinstance(videos[0], dict) and videos[0].get("url"):
                vid = videos[0]
                author = (tweet.get("author") or {}).get("screen_name")
                text = (tweet.get("text") or "").strip()
                title = (text.splitlines()[0][:110].strip() if text else "") or (
                    f"X Video by @{author}" if author else f"X Video {tid}"
                )
                return {
                    "video_url": vid["url"],
                    "title": title,
                    "channel": f"@{author}" if author else "X",
                    "duration_seconds": (
                        float(vid["duration"]) if vid.get("duration") is not None else None
                    ),
                    "video_id": tid,
                    "webpage_url": f"https://x.com/i/status/{tid}",
                }
    except Exception:
        pass

    # 2. api.vxtwitter.com
    try:
        resp = requests.get(
            f"https://api.vxtwitter.com/Twitter/status/{tid}", headers=headers, timeout=15
        )
        if resp.ok:
            data = resp.json() or {}
            media_list = data.get("media_extended") or []
            vid = next(
                (m for m in media_list if isinstance(m, dict) and m.get("type") in {"video", "gif"} and m.get("url")),
                None,
            )
            if vid:
                author = data.get("user_screen_name")
                text = (data.get("text") or "").strip()
                title = (text.splitlines()[0][:110].strip() if text else "") or (
                    f"X Video by @{author}" if author else f"X Video {tid}"
                )
                dur_ms = vid.get("duration_millis")
                return {
                    "video_url": vid["url"],
                    "title": title,
                    "channel": f"@{author}" if author else "X",
                    "duration_seconds": float(dur_ms) / 1000.0 if dur_ms else None,
                    "video_id": tid,
                    "webpage_url": f"https://x.com/i/status/{tid}",
                }
    except Exception:
        pass

    return None


def _resolve_cookiefile(work_dir: Path | None = None) -> tuple[str | None, Path | None]:
    """Optional Netscape cookie file from YT_DLP_COOKIES_FILE or IG_COOKIES_B64 / YT_DLP_COOKIES_B64."""
    path_env = (os.environ.get("YT_DLP_COOKIES_FILE") or "").strip()
    if path_env and Path(path_env).expanduser().is_file():
        return str(Path(path_env).expanduser()), None

    b64_val = (
        os.environ.get("IG_COOKIES_B64")
        or os.environ.get("YT_DLP_COOKIES_B64")
        or ""
    ).strip()
    if not b64_val:
        return None, None
    try:
        raw = base64.b64decode(b64_val)
        target_dir = work_dir or Path("/tmp")
        target_dir.mkdir(parents=True, exist_ok=True)
        cookie_path = target_dir / f".vt-cookies-{os.getpid()}.txt"
        cookie_path.write_bytes(raw)
        return str(cookie_path), cookie_path
    except Exception:
        return None, None


def _parse_instagram_embed_html(page_html: str, shortcode: str) -> dict[str, Any] | None:
    """Extract direct video URL, title/caption, and handle from Instagram embed HTML."""
    video_url: str | None = None

    # Pattern 1: JSON-escaped "video_url":"https:\/\/..."
    m_json = re.search(r'"video_url"\s*:\s*"((?:\\.|[^"\\])+)"', page_html)
    if m_json:
        try:
            video_url = json.loads(f'"{m_json.group(1)}"')
        except Exception:
            video_url = m_json.group(1).replace("\\/", "/").replace("\\u0026", "&")

    # Pattern 2: <video ... src="..."> or <source src="...">
    if not video_url:
        m_tag = re.search(
            r'<(?:video|source)[^>]+src=["\']([^"\']+\.mp4[^"\']*)["\']',
            page_html,
            re.IGNORECASE,
        )
        if m_tag:
            video_url = html.unescape(m_tag.group(1))

    if not video_url or not video_url.startswith("http"):
        return None

    username: str | None = None
    m_user = re.search(r'"username"\s*:\s*"([A-Za-z0-9._]+)"', page_html)
    if m_user:
        username = m_user.group(1)

    caption: str | None = None
    m_cap = re.search(r'class="Caption"[^>]*>(.*?)</div>', page_html, re.DOTALL | re.IGNORECASE)
    if m_cap:
        text = re.sub(r"<[^>]+>", " ", m_cap.group(1))
        text = html.unescape(re.sub(r"\s+", " ", text)).strip()
        if text:
            caption = text
    if not caption:
        m_edge = re.search(
            r'"edge_media_to_caption"\s*:\s*\{"edges"\s*:\s*\[\{"node"\s*:\s*\{"text"\s*:\s*"((?:\\.|[^"\\])+)"',
            page_html,
        )
        if m_edge:
            try:
                caption = json.loads(f'"{m_edge.group(1)}"').strip()
            except Exception:
                pass

    title = (caption.splitlines()[0][:110].strip() if caption else "") or (
        f"Instagram Reel by @{username}" if username else f"Instagram Reel {shortcode}"
    )

    duration: float | None = None
    m_dur = re.search(r'"video_duration"\s*:\s*([0-9]+(?:\.[0-9]+)?)', page_html)
    if m_dur:
        try:
            duration = float(m_dur.group(1))
        except ValueError:
            pass

    return {
        "video_url": video_url,
        "title": title,
        "channel": f"@{username}" if username else "Instagram",
        "duration_seconds": duration,
        "video_id": shortcode,
        "webpage_url": f"https://www.instagram.com/reel/{shortcode}/",
    }


def _extract_instagram_public_info(url: str) -> dict[str, Any] | None:
    """Cookie-free public fallback for Instagram Reels via GraphQL and Embed endpoints."""
    shortcode = extract_instagram_shortcode(url)
    if not shortcode:
        return None

    headers = {
        "User-Agent": _BROWSER_UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    # 1. Public captioned embed page (most resilient across cloud IPs)
    for embed_url in (
        f"https://www.instagram.com/reel/{shortcode}/embed/captioned/",
        f"https://www.instagram.com/p/{shortcode}/embed/captioned/",
    ):
        try:
            resp = requests.get(embed_url, headers=headers, timeout=15)
            if resp.ok and resp.text:
                parsed = _parse_instagram_embed_html(resp.text, shortcode)
                if parsed:
                    return parsed
        except Exception:
            continue

    # 2. Public Instagram web GraphQL query
    try:
        gql_headers = {
            "User-Agent": _BROWSER_UA,
            "X-IG-App-ID": "936619743392459",
            "X-ASBD-ID": "129477",
            "X-CSRFToken": "missing",
            "Referer": f"https://www.instagram.com/reel/{shortcode}/",
        }
        resp = requests.post(
            "https://www.instagram.com/graphql/query",
            headers=gql_headers,
            data={
                "variables": json.dumps({"shortcode": shortcode}),
                "doc_id": "8845758582119845",
            },
            timeout=15,
        )
        if resp.ok:
            payload = resp.json()
            media = (payload.get("data") or {}).get("xdt_shortcode_media") or {}
            video_url = media.get("video_url")
            if video_url:
                owner = (media.get("owner") or {}).get("username")
                edges = ((media.get("edge_media_to_caption") or {}).get("edges") or [])
                cap = ""
                if edges and isinstance(edges[0], dict):
                    cap = str(((edges[0].get("node") or {}).get("text")) or "").strip()
                title = (cap.splitlines()[0][:110].strip() if cap else "") or (
                    f"Instagram Reel by @{owner}" if owner else f"Instagram Reel {shortcode}"
                )
                return {
                    "video_url": video_url,
                    "title": title,
                    "channel": f"@{owner}" if owner else "Instagram",
                    "duration_seconds": (
                        float(media["video_duration"])
                        if media.get("video_duration") is not None
                        else None
                    ),
                    "video_id": shortcode,
                    "webpage_url": f"https://www.instagram.com/reel/{shortcode}/",
                }
    except Exception:
        pass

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

    if is_pdf_url(source):
        parsed = urlparse(source.strip())
        stem = Path(parsed.path).stem.replace("-", " ").replace("_", " ").strip() or "PDF Document"
        return VideoMetadata(
            source=source.strip(),
            title=stem,
            is_url=True,
            channel=parsed.netloc or "PDF",
            extractor="context-dev-pdf",
            webpage_url=source.strip(),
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

    norm_source = (
        normalize_instagram_url(source)
        if is_instagram_url(source)
        else (normalize_twitter_url(source) if is_twitter_url(source) else source)
    )
    cookiefile, temp_cookie = _resolve_cookiefile()
    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "http_headers": {"User-Agent": _BROWSER_UA},
    }
    if cookiefile:
        ydl_opts["cookiefile"] = cookiefile

    try:
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(norm_source, download=False)
        except Exception as ydl_exc:
            if is_instagram_url(norm_source):
                from .context_dev import has_context_dev_key, scrape_instagram_post

                ig_info = None
                if has_context_dev_key():
                    try:
                        ig_info = scrape_instagram_post(norm_source)
                    except Exception:
                        ig_info = None
                if not ig_info:
                    ig_info = _extract_instagram_public_info(norm_source)
                if ig_info:
                    return VideoMetadata(
                        source=norm_source,
                        title=ig_info["title"],
                        is_url=True,
                        channel=ig_info.get("channel"),
                        duration_seconds=ig_info.get("duration_seconds"),
                        video_id=ig_info.get("video_id"),
                        extractor="Instagram",
                        webpage_url=ig_info.get("webpage_url") or norm_source,
                    )
                raise RuntimeError(
                    "Instagram blocked extraction for this Reel (login or rate-limit wall). "
                    "Make sure the Reel is public, or configure CONTEXT_DEV_API_KEY or IG_COOKIES_B64 on the server. "
                    f"(yt-dlp: {ydl_exc})"
                ) from ydl_exc
            if is_tiktok_url(norm_source):
                from .context_dev import has_context_dev_key, scrape_tiktok_video

                if has_context_dev_key():
                    try:
                        tt_info = scrape_tiktok_video(norm_source)
                        if tt_info:
                            return VideoMetadata(
                                source=norm_source,
                                title=tt_info["title"],
                                is_url=True,
                                channel=tt_info.get("channel"),
                                duration_seconds=tt_info.get("duration_seconds"),
                                video_id=tt_info.get("video_id"),
                                extractor="TikTok",
                                webpage_url=tt_info.get("webpage_url") or norm_source,
                            )
                    except Exception:
                        pass
            if is_twitter_url(norm_source):
                tw_info = _extract_twitter_public_info(norm_source)
                if tw_info:
                    return VideoMetadata(
                        source=norm_source,
                        title=tw_info["title"],
                        is_url=True,
                        channel=tw_info.get("channel"),
                        duration_seconds=tw_info.get("duration_seconds"),
                        video_id=tw_info.get("video_id"),
                        extractor="Twitter",
                        webpage_url=tw_info.get("webpage_url") or norm_source,
                    )
            raise
    finally:
        if temp_cookie and temp_cookie.exists():
            temp_cookie.unlink(missing_ok=True)

    upload_date = info.get("upload_date")
    if upload_date and len(upload_date) == 8:
        upload_date = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:8]}"

    channel = (info.get("channel") or info.get("uploader") or "").strip() or None
    return VideoMetadata(
        source=norm_source,
        title=(info.get("title") or "Untitled Video").strip(),
        is_url=True,
        channel=channel,
        duration_seconds=float(info["duration"]) if info.get("duration") is not None else None,
        upload_date=upload_date,
        video_id=(
            info.get("id")
            or extract_youtube_id(norm_source)
            or extract_instagram_shortcode(norm_source)
            or extract_tweet_id(norm_source)
        ),
        extractor=info.get("extractor_key") or info.get("extractor"),
        webpage_url=info.get("webpage_url") or norm_source,
    )


def prepare_audio(source: str, work_dir: Path, *, copy_local: bool = False) -> Path:
    """Download or locate audio suitable for Whisper transcription without redundant transcoding."""
    work_dir.mkdir(parents=True, exist_ok=True)

    if is_url(source):
        norm_source = (
            normalize_instagram_url(source)
            if is_instagram_url(source)
            else (normalize_twitter_url(source) if is_twitter_url(source) else source)
        )
        out_template = str(work_dir / "audio.%(ext)s")
        has_ffmpeg = bool(shutil.which("ffmpeg"))
        # Without ffmpeg (e.g., Vercel serverless), request a single progressive audio/mp4 stream
        # so yt-dlp never fails trying to mux separate video + audio tracks.
        fmt_selector = (
            "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio/best"
            if has_ffmpeg
            else "bestaudio[ext=m4a]/best[ext=mp4]/bestaudio[ext=webm]/best"
        )
        cookiefile, temp_cookie = _resolve_cookiefile(work_dir)
        ydl_opts: dict[str, Any] = {
            "format": fmt_selector,
            "outtmpl": out_template,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "concurrent_fragment_downloads": 4,
            "http_headers": {"User-Agent": _BROWSER_UA},
        }
        if cookiefile:
            ydl_opts["cookiefile"] = cookiefile

        try:
            try:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([norm_source])
            except Exception as ydl_exc:
                if is_instagram_url(norm_source) or is_twitter_url(norm_source) or is_tiktok_url(norm_source):
                    pub_info = None
                    if is_instagram_url(norm_source):
                        from .context_dev import has_context_dev_key, scrape_instagram_post

                        if has_context_dev_key():
                            try:
                                pub_info = scrape_instagram_post(norm_source)
                            except Exception:
                                pub_info = None
                        if not pub_info:
                            pub_info = _extract_instagram_public_info(norm_source)
                    elif is_tiktok_url(norm_source):
                        from .context_dev import has_context_dev_key, scrape_tiktok_video

                        if has_context_dev_key():
                            try:
                                pub_info = scrape_tiktok_video(norm_source)
                            except Exception:
                                pub_info = None
                    else:
                        pub_info = _extract_twitter_public_info(norm_source)

                    if pub_info and pub_info.get("video_url"):
                        dest = work_dir / "audio.mp4"
                        ref = (
                            "https://www.instagram.com/"
                            if is_instagram_url(norm_source)
                            else ("https://www.tiktok.com/" if is_tiktok_url(norm_source) else "https://x.com/")
                        )
                        with requests.get(
                            pub_info["video_url"],
                            headers={"User-Agent": _BROWSER_UA, "Referer": ref},
                            stream=True,
                            timeout=30,
                        ) as resp:
                            resp.raise_for_status()
                            with dest.open("wb") as fh:
                                for chunk in resp.iter_content(chunk_size=65536):
                                    if chunk:
                                        fh.write(chunk)
                        if dest.stat().st_size > 0:
                            return dest
                    if is_instagram_url(norm_source):
                        raise RuntimeError(
                            "Could not download this Instagram Reel (it may be private or rate-limited on this IP). "
                            "Configure CONTEXT_DEV_API_KEY or IG_COOKIES_B64 on the server, or run locally. "
                            f"(yt-dlp: {ydl_exc})"
                        ) from ydl_exc
                raise
        finally:
            if temp_cookie and temp_cookie.exists():
                temp_cookie.unlink(missing_ok=True)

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
