from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from video_transcriber.cli import build_parser
from video_transcriber.formatters import (
    format_srt_timestamp,
    format_timestamp,
    group_segments_into_paragraphs,
    render_json,
    render_markdown,
    render_srt,
    render_text,
    write_outputs,
)
from video_transcriber.mcp_server import (
    get_video_info,
    mcp,
    save_transcript_files,
)
from video_transcriber.mcp_server import transcribe_video as mcp_transcribe_video
from video_transcriber.models import TranscriptResult, TranscriptSegment, VideoMetadata
from video_transcriber.sources import (
    extract_youtube_id,
    is_direct_media_url,
    is_url,
    slugify,
)
from video_transcriber.transcribers import _parse_vtt_or_srt
from video_transcriber.web import _infer_stage_and_progress, _safe_transcript_dir, create_app


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/watch?app=desktop&v=dQw4w9WgXcQ&ra=m", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?si=abc", "dQw4w9WgXcQ"),
        ("https://m.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/live/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://vimeo.com/123456789", None),
        ("/path/to/local/video.mp4", None),
    ],
)
def test_extract_youtube_id(url: str, expected: str | None) -> None:
    assert extract_youtube_id(url) == expected


def test_is_url_and_slugify() -> None:
    assert is_url("https://example.com/video")
    assert is_url("http://example.com/video")
    assert not is_url("/tmp/video.mp4")
    assert not is_url("video.mp4")
    assert is_direct_media_url("https://cdn.example.com/clip.mp4?token=123")
    assert is_direct_media_url("https://cdn.example.com/audio.MP3")
    assert not is_direct_media_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert not is_direct_media_url("/tmp/video.mp4")
    assert slugify("Hello, World! 30% Reply Rate?") == "hello-world-30-reply-rate"


def test_timestamps() -> None:
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65) == "01:05"
    assert format_timestamp(3661) == "01:01:01"
    assert format_srt_timestamp(1.234) == "00:00:01,234"
    assert format_srt_timestamp(3661.5) == "01:01:01,500"


def test_parse_vtt_deduplicates_rolling_captions(tmp_path: Path) -> None:
    vtt = tmp_path / "sample.vtt"
    vtt.write_text(
        """WEBVTT

00:00:00.000 --> 00:00:02.000
Hello world

00:00:02.000 --> 00:00:04.000
Hello world how are you

00:00:04.000 --> 00:00:06.000
<i>Doing great!</i>
""",
        encoding="utf-8",
    )
    segments = _parse_vtt_or_srt(vtt)
    assert [s.text for s in segments] == ["Hello world", "how are you", "Doing great!"]


def test_formatters_and_write_outputs(tmp_path: Path) -> None:
    meta = VideoMetadata(
        source="https://www.youtube.com/watch?v=abc123",
        title="Demo Video",
        is_url=True,
        channel="Test Channel",
        duration_seconds=125.0,
        upload_date="2026-12-01",
        video_id="abc123",
        extractor="Youtube",
        webpage_url="https://www.youtube.com/watch?v=abc123",
    )
    segments = [
        TranscriptSegment(0.0, 2.5, "Welcome to the demo."),
        TranscriptSegment(2.6, 5.0, "This is the second sentence."),
        TranscriptSegment(10.0, 12.0, "After a pause, a new paragraph."),
    ]
    result = TranscriptResult(
        metadata=meta,
        segments=segments,
        method="faster-whisper",
        language="en",
        model="base",
    )

    paragraphs = group_segments_into_paragraphs(segments)
    assert len(paragraphs) == 2
    assert paragraphs[0][1] == "Welcome to the demo. This is the second sentence."
    assert paragraphs[1][1] == "After a pause, a new paragraph."

    md = render_markdown(result)
    assert "# Demo Video" in md
    assert "**[00:00]** Welcome to the demo." in md
    assert "**[00:10]** After a pause, a new paragraph." in md

    txt = render_text(result)
    assert "Welcome to the demo. This is the second sentence.\n\nAfter a pause" in txt

    srt = render_srt(result)
    assert "00:00:00,000 --> 00:00:02,500" in srt

    data = json.loads(render_json(result))
    assert data["segment_count"] == 3
    assert data["model"] == "base"

    written = write_outputs(result, tmp_path / "out", ["md", "txt", "srt", "json"])
    assert set(written.keys()) == {"md", "txt", "srt", "json"}
    assert all(p.exists() for p in written.values())


def test_cli_parser_defaults() -> None:
    parser = build_parser()
    args = parser.parse_args(["https://youtu.be/abc123"])
    assert args.mode == "auto"
    assert args.model == "base"
    assert args.formats == "md,txt,srt,json"


def test_mcp_server_tools_and_execution(tmp_path: Path) -> None:
    tool_names = set(mcp._tool_manager._tools.keys())
    assert {"get_video_info", "transcribe_video", "save_transcript_files"}.issubset(tool_names)

    fake_meta = VideoMetadata(
        source="https://youtu.be/abc123",
        title="Mock Video",
        is_url=True,
        channel="Mock Channel",
        duration_seconds=90.0,
        video_id="abc123",
    )
    fake_result = TranscriptResult(
        metadata=fake_meta,
        segments=[TranscriptSegment(0.0, 3.0, "Hello from MCP.")],
        method="youtube-manual-captions",
        language="en",
    )

    with patch("video_transcriber.mcp_server.get_video_metadata", return_value=fake_meta):
        info = get_video_info("https://youtu.be/abc123")
        assert info["title"] == "Mock Video"
        assert info["duration_formatted"] == "01:30"

    with patch("video_transcriber.mcp_server._transcribe_video", return_value=fake_result):
        out = mcp_transcribe_video("https://youtu.be/abc123", output_format="txt")
        assert out["word_count"] == 3
        assert "Hello from MCP." in out["transcript"]

        saved = save_transcript_files(
            "https://youtu.be/abc123",
            output_dir=str(tmp_path / "saved"),
            formats=["md", "json"],
        )
        assert set(saved["saved_files"].keys()) == {"md", "json"}
        assert Path(saved["saved_files"]["md"]).exists()


def test_web_app_routes_and_security(tmp_path: Path) -> None:
    import asyncio

    # Path traversal guard
    assert _safe_transcript_dir(tmp_path, "../etc") is None
    assert _safe_transcript_dir(tmp_path, "valid-slug_1") == (tmp_path / "valid-slug_1").resolve()

    stage, prog = _infer_stage_and_progress("  Whisper progress: 60%", 50)
    assert stage == "Transcribing (60%)"
    assert prog >= 70

    # Seed a saved transcript
    meta = VideoMetadata(
        source="https://youtu.be/abc123",
        title="Web UI Sample",
        is_url=True,
        duration_seconds=42.0,
        video_id="abc123",
    )
    res = TranscriptResult(
        metadata=meta,
        segments=[TranscriptSegment(0.0, 4.0, "Hello web studio.")],
        method="faster-whisper",
        language="en",
        model="base",
    )
    write_outputs(res, tmp_path / "web-ui-sample", ["md", "txt", "srt", "json"])

    app = create_app(transcripts_dir=tmp_path)

    async def asgi_get(path: str) -> tuple[int, bytes]:
        status_code = 500
        chunks: list[bytes] = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            nonlocal status_code
            if msg["type"] == "http.response.start":
                status_code = msg["status"]
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8420),
        }
        await app(scope, receive, send)
        return status_code, b"".join(chunks)

    code, html = asyncio.run(asgi_get("/"))
    assert code == 200
    assert b"Video Transcriber" in html

    code, caps_body = asyncio.run(asgi_get("/api/capabilities"))
    assert code == 200
    caps = json.loads(caps_body)
    assert caps["device"] in {"cpu", "mps", "cuda"}
    assert "turbo" in caps["models"]

    code, body = asyncio.run(asgi_get("/api/transcripts"))
    assert code == 200
    items = json.loads(body)["items"]
    assert len(items) == 1
    assert items[0]["slug"] == "web-ui-sample"

    code, detail = asyncio.run(asgi_get("/api/transcripts/web-ui-sample"))
    assert code == 200
    assert "Hello web studio." in json.loads(detail)["formats"]["md"]

    code, _ = asyncio.run(asgi_get("/api/transcripts/does-not-exist"))
    assert code == 404
