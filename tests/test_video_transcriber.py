from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from video_transcriber.cli import build_parser
from video_transcriber.formatters import (
    _escape_cue_text,
    _wrap_cue_lines,
    format_srt_timestamp,
    format_timestamp,
    format_vtt_timestamp,
    group_segments_into_paragraphs,
    render_json,
    render_markdown,
    render_srt,
    render_text,
    render_vtt,
    write_outputs,
)
from video_transcriber.mcp_server import (
    get_video_info,
    mcp,
    save_transcript_files,
)
from video_transcriber.mcp_server import transcribe_video as mcp_transcribe_video
from video_transcriber.models import TranscriptResult, TranscriptSegment, VideoMetadata
from video_transcriber.ocr import _reconstruct_layout_blocks
from video_transcriber.skills import (
    build_skill_bundle_zip,
    extract_skills,
    record_naming_memory,
    write_skill_bundle,
)
from video_transcriber.sources import (
    extract_youtube_id,
    is_direct_media_url,
    is_image_file,
    is_image_url,
    is_url,
    slugify,
)
from video_transcriber.transcribers import (
    _filter_quiet_hallucinations,
    _parse_vtt_or_srt,
)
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
    assert args.source == ["https://youtu.be/abc123"]
    assert args.mode == "auto"
    assert args.model == "base"
    assert args.formats == "md,txt,srt,vtt,json"
    assert args.prompt is None

    multi_args = parser.parse_args(["a.png", "b.png", "c.png", "--skills"])
    assert multi_args.source == ["a.png", "b.png", "c.png"]
    assert multi_args.skills is True


def test_vein_vtt_cjk_and_hallucination_guard() -> None:
    import numpy as np

    assert format_vtt_timestamp(61.5) == "00:01:01.500"
    escaped = _escape_cue_text("<b>hello</b> {x} a --> b")
    assert "<\u2060" in escaped
    assert "{\u2060" in escaped
    assert "--\u2060>" in escaped

    wrapped = _wrap_cue_lines("This is a reasonably long subtitle line that should wrap cleanly across two lines.")
    assert len(wrapped) <= 2

    meta = VideoMetadata(source="local.mp4", title="CJK Demo", is_url=False)
    cjk_result = TranscriptResult(
        metadata=meta,
        segments=[
            TranscriptSegment(0.0, 2.0, "こんにちは"),
            TranscriptSegment(2.0, 4.0, "世界"),
        ],
        method="faster-whisper",
        language="ja",
    )
    assert cjk_result.full_text == "こんにちは世界"
    vtt = render_vtt(cjk_result)
    assert vtt.startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:02.000" in vtt

    # Quiet hallucination guard drops silent phantom phrases while preserving speech
    sr = 16000
    rng = np.random.default_rng(42)
    audio = (1e-4 * rng.standard_normal(sr * 10)).astype(np.float32)
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    audio[sr * 1 : sr * 3] += (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    segs = [
        TranscriptSegment(1.0, 3.0, "Real spoken sentence."),
        TranscriptSegment(6.0, 7.5, "Thank you for watching."),
    ]
    kept = _filter_quiet_hallucinations(audio, segs, sample_rate=sr)
    assert [s.text for s in kept] == ["Real spoken sentence."]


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
    write_outputs(res, tmp_path / "web-ui-sample", ["md", "txt", "srt", "vtt", "json"])
    (tmp_path / "web-ui-sample" / "audio.mp3").write_bytes(b"ID3" + b"\x00" * 64)

    app = create_app(transcripts_dir=tmp_path)

    async def asgi_req(
        method: str,
        path: str,
        *,
        query: str = "",
        body_bytes: bytes = b"",
        headers: list[tuple[bytes, bytes]] | None = None,
    ) -> tuple[int, bytes]:
        status_code = 500
        chunks: list[bytes] = []
        sent_body = False
        done_event = asyncio.Event()

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await done_event.wait()
            return {"type": "http.disconnect"}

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
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": query.encode(),
            "headers": headers or [],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8420),
        }
        await app(scope, receive, send)
        return status_code, b"".join(chunks)

    code, html = asyncio.run(asgi_req("GET", "/"))
    assert code == 200
    assert b"Video Transcriber" in html

    code, caps_body = asyncio.run(asgi_req("GET", "/api/capabilities"))
    assert code == 200
    caps = json.loads(caps_body)
    assert caps["device"] in {"cpu", "mps", "cuda"}
    assert "turbo" in caps["models"]

    code, body = asyncio.run(asgi_req("GET", "/api/transcripts"))
    assert code == 200
    items = json.loads(body)["items"]
    assert len(items) == 1
    assert items[0]["slug"] == "web-ui-sample"
    assert items[0]["has_audio"] is True

    code, search_body = asyncio.run(asgi_req("GET", "/api/search", query="q=studio"))
    assert code == 200
    hits = json.loads(search_body)["results"]
    assert len(hits) == 1
    assert hits[0]["slug"] == "web-ui-sample"
    assert hits[0]["match"].lower() == "studio"

    code, rename_body = asyncio.run(
        asgi_req(
            "PATCH",
            "/api/transcripts/web-ui-sample",
            body_bytes=json.dumps({"title": "Renamed Studio"}).encode(),
            headers=[(b"content-type", b"application/json")],
        )
    )
    assert code == 200
    assert json.loads(rename_body)["title"] == "Renamed Studio"

    code, audio_bytes = asyncio.run(
        asgi_req(
            "GET",
            "/api/transcripts/web-ui-sample/audio",
            headers=[(b"range", b"bytes=0-15")],
        )
    )
    assert code in {200, 206}
    assert len(audio_bytes) > 0

    code, detail = asyncio.run(asgi_req("GET", "/api/transcripts/web-ui-sample"))
    assert code == 200
    detail_data = json.loads(detail)
    assert detail_data["metadata"]["title"] == "Renamed Studio"
    assert "Hello web studio." in detail_data["formats"]["md"]
    assert "WEBVTT" in detail_data["formats"]["vtt"]

    code, _ = asyncio.run(asgi_req("GET", "/api/transcripts/does-not-exist"))
    assert code == 404

    # Skills API endpoints
    code, skills_post = asyncio.run(
        asgi_req(
            "POST",
            "/api/transcripts/web-ui-sample/skills",
            body_bytes=json.dumps({"max_skills": 4}).encode(),
            headers=[(b"content-type", b"application/json")],
        )
    )
    assert code == 200
    bundle_data = json.loads(skills_post)
    assert bundle_data["skill_count"] >= 1
    assert ".md)" in bundle_data["index_markdown"]
    assert "SKILL.md" not in bundle_data["index_markdown"]

    code, skills_zip = asyncio.run(asgi_req("GET", "/api/transcripts/web-ui-sample/skills/download"))
    assert code == 200
    assert skills_zip[:2] == b"PK"

    # Rename skill .md filename and verify persisted rename in single + zip download
    code, renamed_skills = asyncio.run(
        asgi_req(
            "PATCH",
            "/api/transcripts/web-ui-sample/skills/0",
            body_bytes=json.dumps({"title": "Custom Slide Skill", "filename": "custom-slide.md"}).encode(),
            headers=[(b"content-type", b"application/json")],
        )
    )
    assert code == 200
    renamed_data = json.loads(renamed_skills)
    assert renamed_data["skills"][0]["title"] == "Custom Slide Skill"
    assert renamed_data["skills"][0]["filename"] == "custom-slide.md"
    assert "# Custom Slide Skill" in renamed_data["skills"][0]["markdown"]

    code, single_md = asyncio.run(asgi_req("GET", "/api/transcripts/web-ui-sample/skills/0/download"))
    assert code == 200
    assert b"# Custom Slide Skill" in single_md

    import io
    import zipfile

    code, renamed_zip = asyncio.run(asgi_req("GET", "/api/transcripts/web-ui-sample/skills/download"))
    assert code == 200
    with zipfile.ZipFile(io.BytesIO(renamed_zip)) as zf:
        assert any(name.endswith("/custom-slide.md") for name in zf.namelist())


def test_deterministic_topic_skill_extraction(tmp_path: Path) -> None:
    meta = VideoMetadata(
        source="https://youtu.be/demo",
        title="B2B Outbound & Inference Systems",
        is_url=True,
        channel="Test Channel",
        duration_seconds=360.0,
    )
    segments = [
        TranscriptSegment(0.0, 20.0, "First, let's talk about deliverability and warm-up domains. Always buy .com domains on Porkbun and warm up your Microsoft inboxes for 5 days before sending. Never send from your primary brand domain or you will land in spam."),
        TranscriptSegment(22.0, 45.0, "Make sure you verify every lead list with Cheap Verifier so your bounce rate stays under 1%. Run Mail Tester every week and drop any domain that scores below 10 out of 10. Keep spintax enabled on Instantly."),
        TranscriptSegment(60.0, 90.0, "Now let's talk about continuous batching and KV cache memory management in LLM inference engines like vLLM and SGLang. Prefill is compute bound while decode is GPU memory bandwidth bound, so separate them with prefill-decode disaggregation."),
        TranscriptSegment(95.0, 130.0, "Use PagedAttention to avoid GPU memory fragmentation across shared prefixes in multi-turn conversations. Route queries with prefix-aware routing so requests hit replicas with warm KV caches and save 50% compute."),
    ]
    res = TranscriptResult(metadata=meta, segments=segments, method="faster-whisper", language="en")

    bundle_a = extract_skills(res, max_skills=4, min_words_per_skill=40)
    bundle_b = extract_skills(res, max_skills=4, min_words_per_skill=40)
    assert bundle_a.to_dict() == bundle_b.to_dict()  # 100% deterministic
    assert bundle_a.skill_count >= 2
    assert all("---\nname:" in sk.markdown for sk in bundle_a.skills)

    written = write_skill_bundle(bundle_a, tmp_path / "skills")
    assert (tmp_path / "skills" / "INDEX.md").exists()
    assert (tmp_path / "skills" / "skills.json").exists()
    assert len(written) == bundle_a.skill_count + 2

    archive = build_skill_bundle_zip(bundle_a)
    assert archive[:2] == b"PK"


def test_image_ocr_layout_and_image_to_skills() -> None:
    assert is_image_file("/tmp/slide.png")
    assert is_image_file("infographic.WEBP")
    assert not is_image_file("clip.mp4")
    assert is_image_url("https://pbs.twimg.com/media/abc?format=jpg&name=large")
    assert is_image_url("https://cdn.example.com/diagram.png")
    assert not is_image_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    observations = [
        {"text": "1. Cold Email Deliverability", "confidence": 0.99, "x": 0.05, "y": 0.05, "w": 0.5, "h": 0.05},
        {"text": "Always buy .com domains on Porkbun.", "confidence": 0.98, "x": 0.05, "y": 0.14, "w": 0.6, "h": 0.03},
        {"text": "Keep bounce rate under 1%.", "confidence": 0.98, "x": 0.05, "y": 0.18, "w": 0.4, "h": 0.03},
        {"text": "2. LLM Inference Optimization", "confidence": 0.99, "x": 0.05, "y": 0.40, "w": 0.5, "h": 0.05},
        {"text": "Use PagedAttention and continuous batching in vLLM.", "confidence": 0.98, "x": 0.05, "y": 0.49, "w": 0.7, "h": 0.03},
    ]
    blocks = _reconstruct_layout_blocks(observations)
    assert len(blocks) == 4
    assert blocks[0] == "1. Cold Email Deliverability"
    assert "Porkbun" in blocks[1] and "1%" in blocks[1]
    assert blocks[2] == "2. LLM Inference Optimization"

    meta = VideoMetadata(source="slide.png", title="Slide Deck", is_url=False, extractor="image-ocr")
    segs = [
        TranscriptSegment(i * 5.0, i * 5.0 + 3.0, b)
        for i, b in enumerate(blocks)
    ]
    res = TranscriptResult(metadata=meta, segments=segs, method="apple-vision-ocr", language="en")
    bundle = extract_skills(res, max_skills=0)
    assert bundle.skill_count == 2
    assert "Deliverability" in bundle.skills[0].title
    assert "Inference" in bundle.skills[1].title
    # Contextual .md filenames (never generic SKILL.md)
    assert bundle.skills[0].filename.endswith(".md")
    assert bundle.skills[0].filename != "SKILL.md"
    assert bundle.skills[1].filename != "SKILL.md"


def test_contextual_auto_naming_strips_screenshot_names_and_uses_memory(tmp_path: Path) -> None:
    meta = VideoMetadata(
        source="screenshot-2026-12-29T01-54-49-1.png",
        title="screenshot-2026-12-29T01-54-49-1 (+1 more)",
        is_url=False,
        extractor="image-ocr",
    )
    segs = [
        TranscriptSegment(0.0, 1.0, "Image 1: screenshot-2026-12-29T01-54-49-1"),
        TranscriptSegment(4.0, 7.0, "LEARN LINKEDIN OUTREACH IN 2027"),
        TranscriptSegment(10.0, 14.0, "SECTION 02 Build a List of 500 Owners"),
        TranscriptSegment(17.0, 22.0, "Open Sales Navigator and filter headcount 51 to 200 staff."),
        TranscriptSegment(26.0, 27.0, "Image 2: screenshot-2026-12-29T01-54-58-2"),
        TranscriptSegment(30.0, 33.0, "LEARN LINKEDIN OUTREACH IN 2027"),
        TranscriptSegment(36.0, 40.0, "SECTION 08 Answer Him Within 5 Minutes"),
        TranscriptSegment(43.0, 48.0, "Turn on LinkedIn notifications so you reply within 5 minutes."),
    ]
    res = TranscriptResult(metadata=meta, segments=segs, method="apple-vision-ocr", language="en")
    mem_path = tmp_path / ".skill-naming-memory.json"

    bundle = extract_skills(res, max_skills=0, memory_path=mem_path)
    assert bundle.source_title == "Learn LinkedIn Outreach in 2027"
    assert bundle.skill_count == 2
    assert "screenshot" not in bundle.skills[0].filename
    assert "screenshot" not in bundle.skills[1].filename
    assert bundle.skills[0].filename == "build-a-list-of-500-owners.md"
    assert bundle.skills[1].filename == "answer-him-within-5-minutes.md"

    # Save user rename preference into naming memory and verify re-extraction honors it
    record_naming_memory(
        mem_path,
        keywords=bundle.skills[0].keywords,
        title="Sales Navigator 500-Owner List",
        slug="sales-nav-500-owners",
        filename="sales-nav-500-owners.md",
    )
    bundle2 = extract_skills(res, max_skills=0, memory_path=mem_path)
    assert bundle2.skills[0].filename == "sales-nav-500-owners.md"
    assert bundle2.skills[0].title == "Sales Navigator 500-Owner List"


def test_web_folders_and_pinning(tmp_path: Path) -> None:
    import asyncio

    from video_transcriber.web import create_app

    for slug, title in [("chat-one", "Outbound Playbook"), ("chat-two", "Inference Notes")]:
        meta = VideoMetadata(source=f"{slug}.mp4", title=title, is_url=False, duration_seconds=12.0)
        res = TranscriptResult(
            metadata=meta,
            segments=[TranscriptSegment(0.0, 5.0, f"Content for {title}")],
            method="faster-whisper",
            model="turbo",
            language="en",
        )
        write_outputs(res, tmp_path / slug, formats=("md", "txt", "json"))

    app = create_app(transcripts_dir=tmp_path)

    async def req(method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
        body_bytes = json.dumps(payload).encode() if payload is not None else b""
        headers = [(b"content-type", b"application/json")] if payload is not None else []
        sent = False
        done = asyncio.Event()

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        status_code = 0
        chunks: list[bytes] = []

        async def send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    done.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8420),
        }
        await app(scope, receive, send)
        return status_code, json.loads(b"".join(chunks) or b"{}")

    # Create folder
    code, data = asyncio.run(req("POST", "/api/folders", {"name": "Research"}))
    assert code == 201
    folder_id = data["folder"]["id"]
    assert data["folder"]["name"] == "Research"
    assert data["folder"]["collapsed"] is False

    # Rename + collapse folder
    code, data = asyncio.run(
        req("PATCH", f"/api/folders/{folder_id}", {"name": "AI Research", "collapsed": True})
    )
    assert code == 200
    assert data["folder"]["name"] == "AI Research"
    assert data["folder"]["collapsed"] is True

    # Pin chat-one and assign chat-two to folder
    code, data = asyncio.run(req("PATCH", "/api/transcripts/chat-one", {"pinned": True}))
    assert code == 200
    assert data["pinned"] is True

    code, data = asyncio.run(
        req("PATCH", "/api/transcripts/chat-two", {"folder_id": folder_id, "pinned": True})
    )
    assert code == 200
    assert data["folder_id"] == folder_id
    assert data["pinned"] is True

    # Invalid folder_id returns 404
    code, _ = asyncio.run(req("PATCH", "/api/transcripts/chat-one", {"folder_id": "fld-missing"}))
    assert code == 404

    # Listing returns folders, pin order, and annotated items
    code, listing = asyncio.run(req("GET", "/api/transcripts"))
    assert code == 200
    assert len(listing["folders"]) == 1
    assert listing["pinned"] == ["chat-two", "chat-one"]
    by_slug = {it["slug"]: it for it in listing["items"]}
    assert by_slug["chat-one"]["pinned"] is True
    assert by_slug["chat-one"]["folder_id"] is None
    assert by_slug["chat-two"]["pinned"] is True
    assert by_slug["chat-two"]["folder_id"] == folder_id

    # Deleting folder unassigns transcripts without deleting them
    code, data = asyncio.run(req("DELETE", f"/api/folders/{folder_id}"))
    assert code == 200
    assert data["folders"] == []

    code, listing = asyncio.run(req("GET", "/api/transcripts"))
    assert code == 200
    by_slug = {it["slug"]: it for it in listing["items"]}
    assert set(by_slug.keys()) == {"chat-one", "chat-two"}
    assert by_slug["chat-two"]["folder_id"] is None
    assert by_slug["chat-two"]["pinned"] is True

    # Unpin chat-one & verify persisted file exists
    code, data = asyncio.run(req("PATCH", "/api/transcripts/chat-one", {"pinned": False}))
    assert code == 200
    assert data["pinned"] is False
    assert (tmp_path / ".library-organization.json").exists()


def test_web_password_protection(tmp_path: Path) -> None:
    import asyncio

    from video_transcriber.web import create_app

    app = create_app(transcripts_dir=tmp_path, access_password="super-secret-pass")

    async def req(
        method: str,
        path: str,
        payload: dict | None = None,
        extra_headers: list[tuple[bytes, bytes]] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        body_bytes = json.dumps(payload).encode() if payload is not None else b""
        headers = list(extra_headers or [])
        if payload is not None:
            headers.append((b"content-type", b"application/json"))
        sent = False
        done = asyncio.Event()

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        status_code = 0
        resp_headers: dict[str, str] = {}
        chunks: list[bytes] = []

        async def send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                for k, v in message.get("headers", []):
                    resp_headers[k.decode().lower()] = v.decode()
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    done.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8420),
        }
        await app(scope, receive, send)
        return status_code, resp_headers, b"".join(chunks)

    # Healthcheck stays open for Railway/Docker probes
    code, _, _ = asyncio.run(req("GET", "/api/health"))
    assert code == 200

    # Protected routes reject unauthenticated traffic
    code, _, _ = asyncio.run(req("GET", "/api/transcripts"))
    assert code == 401
    code, _, body = asyncio.run(req("GET", "/"))
    assert code == 401
    assert b"Access password" in body

    # Wrong password fails
    code, _, _ = asyncio.run(req("POST", "/api/auth/login", {"password": "wrong"}))
    assert code == 401

    # Correct password sets HttpOnly session cookie
    code, headers, _ = asyncio.run(
        req("POST", "/api/auth/login", {"password": "super-secret-pass"})
    )
    assert code == 200
    set_cookie = headers.get("set-cookie", "")
    assert "vt_session=" in set_cookie
    cookie_pair = set_cookie.split(";", 1)[0]

    # Authenticated request succeeds with session cookie
    code, _, body = asyncio.run(
        req("GET", "/api/transcripts", extra_headers=[(b"cookie", cookie_pair.encode())])
    )
    assert code == 200
    assert json.loads(body)["items"] == []

    # Bearer token also works
    code, _, _ = asyncio.run(
        req(
            "GET",
            "/api/transcripts",
            extra_headers=[(b"authorization", b"Bearer super-secret-pass")],
        )
    )
    assert code == 200


def test_instagram_reel_parsing_and_embed_extractor() -> None:
    from video_transcriber.sources import (
        _parse_instagram_embed_html,
        extract_instagram_shortcode,
        is_instagram_url,
        normalize_instagram_url,
    )

    urls = [
        ("https://www.instagram.com/reel/C8abc123XYZ/?igsh=foo", "C8abc123XYZ"),
        ("https://instagram.com/reels/D9xyz_98765/", "D9xyz_98765"),
        ("https://www.instagram.com/creator_handle/reel/A1b2C3d4E5/", "A1b2C3d4E5"),
        ("https://instagr.am/p/Z9y8X7w6V5/", "Z9y8X7w6V5"),
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", None),
    ]
    for url, expected in urls:
        assert extract_instagram_shortcode(url) == expected
        assert is_instagram_url(url) is (expected is not None)

    assert (
        normalize_instagram_url("https://m.instagram.com/reels/C8abc123XYZ/?utm_source=ig_web")
        == "https://www.instagram.com/reel/C8abc123XYZ/"
    )

    fake_embed = (
        '<html><script>{"video_url":"https:\\/\\/scontent.cdninstagram.com\\/v\\/reel.mp4?efg=1\\u0026oe=2",'
        '"username":"demo_creator","video_duration":34.5}</script>'
        '<div class="Caption">How to scale cold email in 2027</div></html>'
    )
    parsed = _parse_instagram_embed_html(fake_embed, "C8abc123XYZ")
    assert parsed is not None
    assert parsed["video_url"] == "https://scontent.cdninstagram.com/v/reel.mp4?efg=1&oe=2"
    assert parsed["channel"] == "@demo_creator"
    assert parsed["duration_seconds"] == 34.5
    assert "cold email" in parsed["title"].lower()


def test_cloud_stt_fallback_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from video_transcriber import transcribers

    audio_file = tmp_path / "reel.mp4"
    audio_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    monkeypatch.setattr(transcribers, "_has_local_whisper", lambda: False)
    for k in ("GROQ_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    # Helpful error when no cloud STT key is configured
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        transcribers.transcribe_with_whisper(audio_file)

    # When GROQ_API_KEY is set, dispatches to Groq Whisper endpoint cleanly
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    assert transcribers.detect_cloud_stt_provider() == "groq"

    class _FakeResp:
        ok = True
        status_code = 200

        def json(self):
            return {
                "language": "en",
                "duration": 12.5,
                "segments": [
                    {"start": 0.0, "end": 5.5, "text": "Here is the Instagram Reel hook."},
                    {"start": 5.5, "end": 12.5, "text": "Follow these three steps."},
                ],
            }

    captured: dict[str, object] = {}

    def _fake_post(url, headers=None, data=None, files=None, timeout=None):
        captured["url"] = url
        captured["model"] = (data or {}).get("model")
        return _FakeResp()

    monkeypatch.setattr(transcribers.requests, "post", _fake_post)
    segs, lang, dur = transcribers.transcribe_with_whisper(audio_file)
    assert captured["url"] == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert len(segs) == 2
    assert segs[0].text == "Here is the Instagram Reel hook."
    assert lang == "en"
    assert dur == 12.5


def test_http_mcp_endpoint_and_one_shot_skills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from video_transcriber import mcp_server
    from video_transcriber.web import create_app

    # Seed one saved transcript in the library
    seed_meta = VideoMetadata(
        source="https://www.instagram.com/reel/C8demo999/",
        title="Cold Email Warmup Playbook",
        is_url=True,
        duration_seconds=45.0,
    )
    seed_res = TranscriptResult(
        metadata=seed_meta,
        segments=[
            TranscriptSegment(
                0.0,
                20.0,
                "First, buy secondary .com domains on Porkbun and warm up each inbox for 14 days before outbound.",
            ),
            TranscriptSegment(
                20.0,
                45.0,
                "Always verify every lead list so bounce rates stay under 1 percent and protect domain reputation.",
            ),
        ],
        method="faster-whisper",
        model="turbo",
        language="en",
    )
    write_outputs(seed_res, tmp_path / "cold-email-warmup", formats=("md", "txt", "json"))

    monkeypatch.setattr(mcp_server, "_transcribe_video", lambda *a, **kw: seed_res)

    app = create_app(transcripts_dir=tmp_path)

    async def req(method: str, path: str, payload: dict | None = None) -> tuple[int, dict]:
        body_bytes = json.dumps(payload).encode() if payload is not None else b""
        headers = [(b"content-type", b"application/json")] if payload is not None else []
        sent = False
        done = asyncio.Event()

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        status_code = 0
        chunks: list[bytes] = []

        async def send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    done.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8420),
        }
        await app(scope, receive, send)
        return status_code, json.loads(b"".join(chunks) or b"{}")

    # Discovery GET /mcp
    code, info = asyncio.run(req("GET", "/mcp"))
    assert code == 200
    assert "transcribe_and_extract_skills" in info["tools"]

    # JSON-RPC initialize & tools/list
    code, init = asyncio.run(req("POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
    assert code == 200
    assert init["result"]["serverInfo"]["name"] == "video-transcriber"

    code, listed = asyncio.run(req("POST", "/mcp", {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}))
    assert code == 200
    tool_names = {t["name"] for t in listed["result"]["tools"]}
    assert {"transcribe_and_extract_skills", "list_library_transcripts", "get_saved_transcript", "search_library_transcripts"}.issubset(tool_names)

    # JSON-RPC tools/call -> get_saved_transcript returns txt, json, md, and skills immediately
    code, call_resp = asyncio.run(
        req(
            "POST",
            "/mcp",
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "get_saved_transcript",
                    "arguments": {"slug": "cold-email-warmup", "formats": ["txt", "json"], "include_skills": True},
                },
            },
        )
    )
    assert code == 200
    structured = call_resp["result"]["structuredContent"]
    assert "Porkbun" in structured["txt"]
    assert isinstance(structured["json"], dict)
    assert structured["skill_count"] >= 1
    assert structured["skills"][0]["filename"].endswith(".md")

    # One-shot REST /api/v1/transcribe returns txt, json, and skills immediately
    code, rest_data = asyncio.run(
        req(
            "POST",
            "/api/v1/transcribe",
            {"source": "https://www.instagram.com/reel/C8demo999/", "include_skills": True, "formats": ["txt", "json"]},
        )
    )
    assert code == 200
    assert "Porkbun" in rest_data["txt"]
    assert isinstance(rest_data["json"], dict)
    assert rest_data["skill_count"] >= 1


def test_twitter_x_video_url_parsing() -> None:
    from video_transcriber.sources import extract_tweet_id, is_twitter_url, normalize_twitter_url

    assert extract_tweet_id("https://x.com/elonmusk/status/1876543210987654321?s=20") == "1876543210987654321"
    assert extract_tweet_id("https://twitter.com/user/status/1876543210987654321/video/1") == "1876543210987654321"
    assert extract_tweet_id("https://mobile.x.com/i/web/status/1876543210987654321") == "1876543210987654321"
    assert is_twitter_url("https://fxtwitter.com/user/status/1876543210987654321")
    assert not is_twitter_url("https://x.com/home")
    assert (
        normalize_twitter_url("https://twitter.com/user/status/1876543210987654321?s=46")
        == "https://x.com/i/status/1876543210987654321"
    )


def test_context_dev_scrape_webpage_pdf_social_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from video_transcriber import context_dev
    from video_transcriber.web import create_app

    # 1. Missing key is rejected cleanly with 503 and never leaks secrets
    monkeypatch.delenv("CONTEXT_DEV_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    assert context_dev.has_context_dev_key() is False
    with pytest.raises(context_dev.ContextDevError) as exc_info:
        context_dev.scrape_webpage_or_pdf("https://example.com/guide")
    assert exc_info.value.error_code == "MISSING_API_KEY"
    assert exc_info.value.status_code == 503

    # Local gitignored .env fallback loads key without needing XML plist edits
    (tmp_path / ".env").write_text('CONTEXT_DEV_API_KEY="ctxt_secret_from_dotenv"\n', encoding="utf-8")
    assert context_dev.has_context_dev_key() is True
    (tmp_path / ".env").unlink()

    # 2. Invalid/private URLs rejected before making any network call
    for bad_url in ("", "not-a-url", "ftp://example.com/a", "http://127.0.0.1:8420/admin", "http://10.0.0.1/x"):
        with pytest.raises(ValueError):
            context_dev.validate_public_http_url(bad_url)

    # Configure fake server-only key (must never appear in responses or error text)
    fake_secret = "ctxt_secret_never_leak_999"
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", fake_secret)
    assert context_dev.has_context_dev_key() is True

    calls: list[dict] = []

    class _MockResp:
        def __init__(self, status_code: int, payload: dict, headers: dict | None = None):
            self.status_code = status_code
            self.ok = 200 <= status_code < 300
            self._payload = payload
            self.headers = headers or {}

        def json(self):
            return self._payload

    def _fake_post(url, headers=None, json=None, timeout=None):
        assert url == "https://api.context.dev/v1/web/scrape"
        assert headers["Authorization"] == f"Bearer {fake_secret}"
        calls.append(json)
        target = json["url"]
        parse_parser = (json.get("parseParams") or {}).get("parser")

        if parse_parser == "instagram-post":
            return _MockResp(
                200,
                {
                    "parsed": {
                        "type": "instagram-post",
                        "requested": True,
                        "success": True,
                        "data": {
                            "id": "123",
                            "shortcode": "DeckcQnA23l",
                            "url": target,
                            "type": "reel",
                            "caption": "AI Agents Cold Email Playbook",
                            "owner": {"id": "1", "username": "machina_ai"},
                            "video_duration_seconds": 42.0,
                            "video_url": "https://cdn.example.com/reel.mp4",
                            "thumbnail_url": "https://cdn.example.com/thumb.jpg",
                        },
                    }
                },
            )
        if parse_parser == "tiktok-video":
            return _MockResp(
                200,
                {
                    "parsed": {
                        "type": "tiktok-video",
                        "requested": True,
                        "success": True,
                        "data": {
                            "id": "998877",
                            "url": target,
                            "type": "video",
                            "caption": "How to build AI workflows",
                            "author": {"id": "2", "username": "builder"},
                            "video_duration_seconds": 28.5,
                            "video_url": "https://cdn.example.com/tiktok.mp4",
                            "image_urls": [],
                        },
                    }
                },
            )
        if "youtube.com" in target:
            return _MockResp(
                200,
                {
                    "metadata": {"title": "Demo YT", "language": "en"},
                    "markdown": {
                        "requested": True,
                        "success": True,
                        "data": "# Demo YT\n\n[00:00] Welcome to the cold email breakdown.\n[00:15] Buy secondary domains on Porkbun first.\n[00:35] Keep bounce rates below 1 percent.",
                    },
                },
            )
        if "scanned.pdf" in target:
            pdf_opts = ((json.get("sharedParams") or {}).get("parsers") or {}).get("pdf") or {}
            if pdf_opts.get("ocr") != "auto":
                return _MockResp(
                    200,
                    {
                        "markdown": {
                            "requested": True,
                            "success": False,
                            "data": None,
                            "error_code": "PDF_IMAGES_ONLY",
                            "message": "PDF has no text layer.",
                        }
                    },
                )
            return _MockResp(
                200,
                {
                    "metadata": {"title": "Scanned Guide"},
                    "markdown": {
                        "requested": True,
                        "success": True,
                        "data": "# Scanned Guide\n\nStep 1: Warm up inboxes for 14 days.\n\nStep 2: Verify leads before sending.",
                    },
                },
            )
        if "empty.example.com" in target:
            return _MockResp(200, {"markdown": {"requested": True, "success": True, "data": "   "}})
        if "ratelimit.example.com" in target:
            return _MockResp(
                429,
                {"error_code": "RATE_LIMITED", "message": "Slow down"},
                headers={"Retry-After": "30"},
            )
        return _MockResp(
            200,
            {
                "url": target,
                "metadata": {"title": "2027 Outbound Playbook", "language": "en"},
                "markdown": {
                    "requested": True,
                    "success": True,
                    "data": (
                        "# 2027 Outbound Playbook\n\n"
                        "## Domain Warmup & Deliverability\n\n"
                        "Always buy secondary .com domains on Porkbun and warm up each inbox for 14 days before sending campaigns.\n\n"
                        "## Lead Verification & Reply Handling\n\n"
                        "Verify every contact list to keep bounce rates under 1 percent and answer positive replies within 5 minutes."
                    ),
                },
            },
        )

    monkeypatch.setattr(context_dev.requests, "post", _fake_post)

    # 3. Pre-built Instagram & TikTok parsers match official schema
    ig = context_dev.scrape_instagram_post("https://www.instagram.com/reel/DeckcQnA23l/")
    assert ig["video_url"] == "https://cdn.example.com/reel.mp4"
    assert ig["channel"] == "@machina_ai"
    assert ig["duration_seconds"] == 42.0

    tt = context_dev.scrape_tiktok_video("https://www.tiktok.com/@builder/video/998877")
    assert tt["video_url"] == "https://cdn.example.com/tiktok.mp4"
    assert tt["channel"] == "@builder"

    # 4. YouTube markdown transcript extraction
    yt_segs, yt_lang = context_dev.scrape_youtube_transcript("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert len(yt_segs) == 3
    assert yt_lang == "en"
    assert "Porkbun" in yt_segs[1].text

    # 5. Scanned PDF automatically retries with pdf.ocr = "auto"
    pdf_res = context_dev.scrape_webpage_or_pdf("https://example.com/scanned.pdf", start_page=1, end_page=3)
    assert pdf_res.metadata.extractor == "context-dev-pdf"
    assert "Warm up inboxes" in pdf_res.full_text

    # 6. Empty content & 429 rate-limit error handling (and never leaks API key)
    with pytest.raises(context_dev.ContextDevError) as empty_exc:
        context_dev.scrape_webpage_or_pdf("https://empty.example.com/blank")
    assert empty_exc.value.error_code == "EMPTY_CONTENT"
    assert fake_secret not in str(empty_exc.value)

    with pytest.raises(context_dev.ContextDevError) as rl_exc:
        context_dev.scrape_webpage_or_pdf("https://ratelimit.example.com/page")
    assert rl_exc.value.status_code == 429
    assert "30s" in str(rl_exc.value)
    assert fake_secret not in str(rl_exc.value)

    # 7. End-to-end POST /api/scrape & /api/capabilities ASGI test (zero secret leakage)
    app = create_app(transcripts_dir=tmp_path)

    async def req(method: str, path: str, payload: dict | None = None) -> tuple[int, bytes]:
        body_bytes = json.dumps(payload).encode() if payload is not None else b""
        headers = [(b"content-type", b"application/json")] if payload is not None else []
        sent = False
        done = asyncio.Event()

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body_bytes, "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        status_code = 0
        chunks: list[bytes] = []

        async def send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    done.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": headers,
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8420),
        }
        await app(scope, receive, send)
        return status_code, b"".join(chunks)

    code, cap_raw = asyncio.run(req("GET", "/api/capabilities"))
    assert code == 200
    assert fake_secret.encode() not in cap_raw
    assert json.loads(cap_raw)["context_dev_configured"] is True

    code, bad_raw = asyncio.run(req("POST", "/api/scrape", {"url": "http://127.0.0.1/nope"}))
    assert code == 400

    code, ok_raw = asyncio.run(
        req(
            "POST",
            "/api/scrape",
            {"url": "https://example.com/playbook", "include_skills": True, "save_to_library": True},
        )
    )
    assert code == 200
    assert fake_secret.encode() not in ok_raw
    ok_data = json.loads(ok_raw)
    assert ok_data["metadata"]["title"] == "2027 Outbound Playbook"
    assert ok_data["skill_count"] >= 1
    assert ok_data["skills"][0]["filename"].endswith(".md")
    assert (tmp_path / ok_data["slug"] / "transcript.md").exists()
