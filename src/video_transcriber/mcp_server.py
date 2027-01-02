from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Literal

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - lightweight serverless fallback

    class MCPServer:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def tool(self):
            def _decorator(fn: Any) -> Any:
                return fn

            return _decorator

        def run(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("Install the 'mcp' package to run stdio/SSE transport.")

from .context_dev import scrape_webpage_or_pdf
from .formatters import (
    format_timestamp,
    render_json,
    render_markdown,
    render_srt,
    render_text,
    render_vtt,
    write_outputs,
)
from .ocr import extract_text_from_images
from .skills import extract_skills as _extract_skills
from .skills import load_skill_bundle, load_transcript_result, write_skill_bundle
from .sources import get_video_metadata, is_image_source, slugify
from .transcribers import transcribe_video as _transcribe_video

mcp = MCPServer(
    name="video-transcriber",
    title="Video Transcriber",
    description=(
        "Transcribe any video URL (YouTube, Instagram Reels, Vimeo, Loom, X, TikTok, 1,000+ yt-dlp sites), "
        "local media file, or image(s), and immediately extract deterministic context-named SKILL .md files, "
        "plain text (.txt), Markdown (.md), SRT/VTT, and structured JSON."
    ),
    version="0.2.0",
)


def _stderr_log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _default_transcripts_dir() -> Path:
    env_dir = (os.environ.get("VT_TRANSCRIPTS_DIR") or "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        return Path("/tmp/vt-transcripts").resolve()
    return (Path.cwd() / "transcripts").resolve()


def _naming_memory_path(base_dir: Path) -> Path:
    return base_dir / ".skill-naming-memory.json"


def _skill_to_payload(sk: Any, *, include_markdown: bool = True) -> dict[str, Any]:
    item: dict[str, Any] = {
        "slug": sk.slug,
        "filename": sk.filename,
        "title": sk.title,
        "description": sk.description,
        "time_range": f"{sk.start_formatted}-{sk.end_formatted}",
        "word_count": sk.word_count,
        "keywords": sk.keywords,
    }
    if include_markdown:
        item["markdown"] = sk.markdown
    return item


@mcp.tool()
def get_video_info(source: str) -> dict[str, Any]:
    """Fetch metadata for a video URL (YouTube, Instagram Reel, etc.) or local media file without transcribing it.

    Args:
        source: Video URL (YouTube, Instagram Reel, or any yt-dlp supported site) or local media file path.
    """
    with contextlib.redirect_stdout(sys.stderr):
        meta = get_video_metadata(source)

    data = meta.to_dict()
    data["duration_formatted"] = (
        format_timestamp(meta.duration_seconds)
        if meta.duration_seconds is not None
        else None
    )
    return data


@mcp.tool()
def transcribe_and_extract_skills(
    source: str,
    mode: Literal["auto", "captions", "whisper"] = "auto",
    model_size: str = "turbo",
    language: str | None = None,
    allow_auto_captions: bool = True,
    formats: list[str] | None = None,
    include_skills: bool = True,
    max_skills: int = 0,
    min_words_per_skill: int = 110,
    save_to_library: bool = False,
    save_to_dir: str | None = None,
    initial_prompt: str | None = None,
) -> dict[str, Any]:
    """One-shot tool: transcribe any video/Reel/audio/image and immediately return txt, json, md, and deterministic context-named skills.

    Ideal for AI agents and external automations that want immediate plain text (.txt),
    structured JSON, Markdown (.md), and ready-to-save contextual skill .md files in a single call.

    Args:
        source: Video URL (YouTube, Instagram Reel, Vimeo, Loom, X, .mp4), local file path, or image URL/path.
        mode: 'auto' (captions if available, else Whisper), 'captions', or 'whisper'.
        model_size: Whisper model size (tiny, base, small, turbo, medium, large-v3).
        language: Optional ISO language code (e.g. 'en'). Auto-detected if omitted.
        allow_auto_captions: Accept auto-generated captions before falling back to Whisper.
        formats: Subset of ['txt', 'json', 'md', 'srt', 'vtt'] to include inline. Defaults to ['txt', 'json', 'md'].
        include_skills: Deterministically parse the transcript into context-named skill .md packages (default: True).
        max_skills: Max number of skills (0 = all detected topics, default: 0).
        min_words_per_skill: Minimum words per skill when segmenting long videos (default: 110).
        save_to_library: Save outputs into the configured transcripts library directory (VT_TRANSCRIPTS_DIR).
        save_to_dir: Optional explicit directory path to write transcript files and skills/ onto disk.
        initial_prompt: Optional vocabulary hint for Whisper.
    """
    selected = [f.lower() for f in (formats or ["txt", "json", "md"])]
    renderers = {
        "md": render_markdown,
        "txt": render_text,
        "srt": render_srt,
        "vtt": render_vtt,
        "json": render_json,
    }
    invalid = [f for f in selected if f not in renderers]
    if invalid:
        raise ValueError(f"Unsupported format(s): {', '.join(invalid)}")

    base_dir = _default_transcripts_dir()
    with contextlib.redirect_stdout(sys.stderr):
        result = _transcribe_video(
            source,
            mode=mode,
            model_size=model_size,
            language=language,
            allow_auto_captions=allow_auto_captions,
            initial_prompt=initial_prompt,
            log=_stderr_log,
        )

        is_img = is_image_source(source) or "ocr" in (result.method or "").lower()
        files_inline: dict[str, Any] = {}
        for fmt in selected:
            if is_img and fmt in {"srt", "vtt"}:
                files_inline[fmt] = ""
            elif fmt == "json":
                files_inline["json"] = json.loads(render_json(result))
            else:
                files_inline[fmt] = renderers[fmt](result)

        out_dir: Path | None = None
        if save_to_dir:
            out_dir = Path(save_to_dir).expanduser().resolve()
        elif save_to_library:
            slug = slugify(result.metadata.title or "video")
            if result.metadata.video_id and result.metadata.video_id.lower() not in slug:
                slug = f"{slug}-{result.metadata.video_id}"
            out_dir = base_dir / slug

        saved_files: dict[str, str] = {}
        if out_dir is not None:
            write_fmts = ["md", "txt", "json"] if is_img else ["md", "txt", "srt", "vtt", "json"]
            written = write_outputs(result, out_dir, write_fmts)
            saved_files = {fmt: str(p) for fmt, p in written.items()}

        skills_list: list[dict[str, Any]] = []
        skill_files: dict[str, str] = {}
        index_markdown = ""
        if include_skills:
            bundle = _extract_skills(
                result,
                max_skills=max_skills,
                min_words_per_skill=min_words_per_skill,
                memory_path=_naming_memory_path(base_dir),
            )
            index_markdown = bundle.index_markdown
            skills_list = [_skill_to_payload(sk, include_markdown=True) for sk in bundle.skills]
            if out_dir is not None:
                written_skills = write_skill_bundle(bundle, out_dir / "skills")
                skill_files = {name: str(p) for name, p in written_skills.items()}

    return {
        "slug": out_dir.name if out_dir is not None else slugify(result.metadata.title or "video"),
        "metadata": result.metadata.to_dict(),
        "method": result.method,
        "language": result.language,
        "model": result.model,
        "segment_count": len(result.segments),
        "word_count": len(result.full_text.split()),
        "txt": files_inline.get("txt"),
        "md": files_inline.get("md"),
        "json": files_inline.get("json"),
        "srt": files_inline.get("srt"),
        "vtt": files_inline.get("vtt"),
        "skill_count": len(skills_list),
        "index_markdown": index_markdown,
        "skills": skills_list,
        "saved_files": saved_files,
        "skill_files": skill_files,
    }


@mcp.tool()
def transcribe_video(
    source: str,
    mode: Literal["auto", "captions", "whisper"] = "auto",
    model_size: str = "base",
    language: str | None = None,
    allow_auto_captions: bool = True,
    output_format: Literal["md", "txt", "srt", "vtt", "json"] = "md",
    save_to_dir: str | None = None,
    initial_prompt: str | None = None,
) -> dict[str, Any]:
    """Transcribe any video URL (YouTube, Instagram Reel, etc.) or local media file and return the transcript.

    Args:
        source: Video URL (YouTube, Instagram Reel, Vimeo, Loom, X, etc.) or local video/audio file path.
        mode: 'auto' uses existing captions when available and falls back to Whisper;
              'captions' only fetches existing captions; 'whisper' always transcribes via Whisper.
        model_size: Faster-Whisper model size (tiny, base, small, turbo, medium, large-v3, distil-large-v3).
        language: Optional ISO language code (e.g. 'en', 'es', 'fr'). Auto-detected if omitted.
        allow_auto_captions: Whether to accept auto-generated captions before falling back to Whisper.
        output_format: Format of the returned transcript string ('md', 'txt', 'srt', 'vtt', or 'json').
        save_to_dir: Optional directory path to also write the transcript file on disk.
        initial_prompt: Optional custom vocabulary or context prompt to guide Whisper.
    """
    renderers = {
        "md": render_markdown,
        "txt": render_text,
        "srt": render_srt,
        "vtt": render_vtt,
        "json": render_json,
    }
    if output_format not in renderers:
        raise ValueError(f"Unsupported output_format: {output_format}")

    with contextlib.redirect_stdout(sys.stderr):
        result = _transcribe_video(
            source,
            mode=mode,
            model_size=model_size,
            language=language,
            allow_auto_captions=allow_auto_captions,
            initial_prompt=initial_prompt,
            log=_stderr_log,
        )

    rendered = renderers[output_format](result)
    saved_files: dict[str, str] = {}
    if save_to_dir:
        out_dir = Path(save_to_dir).expanduser().resolve()
        written = write_outputs(result, out_dir, [output_format])
        saved_files = {fmt: str(path) for fmt, path in written.items()}

    return {
        "metadata": result.metadata.to_dict(),
        "method": result.method,
        "language": result.language,
        "model": result.model,
        "segment_count": len(result.segments),
        "word_count": len(result.full_text.split()),
        "format": output_format,
        "saved_files": saved_files,
        "transcript": rendered,
    }


@mcp.tool()
def save_transcript_files(
    source: str,
    output_dir: str,
    mode: Literal["auto", "captions", "whisper"] = "auto",
    model_size: str = "base",
    language: str | None = None,
    allow_auto_captions: bool = True,
    formats: list[str] | None = None,
    include_skills: bool = False,
    max_skills: int = 0,
    initial_prompt: str | None = None,
) -> dict[str, Any]:
    """Transcribe a video and save transcript files (and optional skills/) directly to disk.

    Args:
        source: Video URL (YouTube, Instagram Reel, etc.) or local video/audio file path.
        output_dir: Directory where transcript files will be written.
        mode: 'auto', 'captions', or 'whisper'.
        model_size: Faster-Whisper model size (default: 'base').
        language: Optional language code (e.g. 'en').
        allow_auto_captions: Whether to accept auto-generated captions before falling back to Whisper.
        formats: List of formats to write from ['md', 'txt', 'srt', 'vtt', 'json']. Defaults to all five.
        include_skills: Also deterministically extract and write context-named skills/ files (default: False).
        max_skills: Max number of skills when include_skills=True (0 = all).
        initial_prompt: Optional custom vocabulary or context prompt to guide Whisper.
    """
    selected_formats = formats or ["md", "txt", "srt", "vtt", "json"]

    with contextlib.redirect_stdout(sys.stderr):
        result = _transcribe_video(
            source,
            mode=mode,
            model_size=model_size,
            language=language,
            allow_auto_captions=allow_auto_captions,
            initial_prompt=initial_prompt,
            log=_stderr_log,
        )

    out_path = Path(output_dir).expanduser().resolve()
    written = write_outputs(result, out_path, selected_formats)

    skill_files: dict[str, str] = {}
    skill_count = 0
    if include_skills:
        bundle = _extract_skills(
            result,
            max_skills=max_skills,
            memory_path=_naming_memory_path(_default_transcripts_dir()),
        )
        written_skills = write_skill_bundle(bundle, out_path / "skills")
        skill_files = {name: str(p) for name, p in written_skills.items()}
        skill_count = bundle.skill_count

    return {
        "metadata": result.metadata.to_dict(),
        "method": result.method,
        "language": result.language,
        "model": result.model,
        "segment_count": len(result.segments),
        "word_count": len(result.full_text.split()),
        "saved_files": {fmt: str(path) for fmt, path in written.items()},
        "skill_count": skill_count,
        "skill_files": skill_files,
    }


@mcp.tool()
def extract_skills_from_transcript(
    transcript_path: str,
    output_dir: str | None = None,
    max_skills: int = 0,
    min_words_per_skill: int = 110,
    include_markdown: bool = True,
) -> dict[str, Any]:
    """Deterministically parse a saved video transcript into modular context-named .md skill files.

    Uses zero-LLM discourse transition detection + TextTiling TF-IDF topic segmentation
    to split a video transcript into distinct topic skills with YAML frontmatter,
    workflows, rules/guardrails, referenced tools/metrics, and timestamped excerpts.

    Args:
        transcript_path: Path to a transcript directory (containing transcript.json) or transcript.json file.
        output_dir: Optional directory to write skills into. Defaults to <transcript_dir>/skills.
        max_skills: Maximum number of topic skills to generate (0 = all, default: 0).
        min_words_per_skill: Minimum words per topic skill (default: 110).
        include_markdown: Return each skill's full Markdown content inline (default: True).
    """
    base_dir = _default_transcripts_dir()
    with contextlib.redirect_stdout(sys.stderr):
        src = Path(transcript_path).expanduser().resolve()
        result = load_transcript_result(src)
        bundle = _extract_skills(
            result,
            max_skills=max_skills,
            min_words_per_skill=min_words_per_skill,
            memory_path=_naming_memory_path(base_dir),
        )
        out_path = (
            Path(output_dir).expanduser().resolve()
            if output_dir
            else ((src if src.is_dir() else src.parent) / "skills")
        )
        written = write_skill_bundle(bundle, out_path)

    return {
        "source_title": bundle.source_title,
        "skill_count": bundle.skill_count,
        "output_dir": str(out_path),
        "saved_files": {name: str(path) for name, path in written.items()},
        "index_markdown": bundle.index_markdown,
        "skills": [_skill_to_payload(sk, include_markdown=include_markdown) for sk in bundle.skills],
    }


@mcp.tool()
def extract_text_and_skills_from_images(
    image_sources: list[str],
    output_dir: str | None = None,
    language: str | None = None,
    generate_skills: bool = True,
    max_skills: int = 0,
) -> dict[str, Any]:
    """Run local OCR (Apple Vision / Tesseract) on unlimited images or image URLs, and optionally parse into context-named .md skill files.

    Args:
        image_sources: List of local image paths (.png, .jpg, .webp, .heic, etc.) or direct image URLs.
        output_dir: Optional directory to save extracted text (md, txt, json) and skills/.
        language: Optional language code (e.g. 'en'). Auto-detected if omitted.
        generate_skills: Whether to deterministically parse the extracted text into context-named skill .md files.
        max_skills: Maximum number of topic skills to generate (0 = all, default: 0).
    """
    base_dir = _default_transcripts_dir()
    with contextlib.redirect_stdout(sys.stderr):
        out_path = Path(output_dir).expanduser().resolve() if output_dir else None
        result = extract_text_from_images(
            image_sources,
            language=language,
            keep_image_dir=out_path,
            log=_stderr_log,
        )
        saved_files: dict[str, str] = {}
        if out_path:
            written = write_outputs(result, out_path, ["md", "txt", "json"])
            saved_files = {fmt: str(p) for fmt, p in written.items()}

        skills_payload: list[dict[str, Any]] = []
        skill_files: dict[str, str] = {}
        if generate_skills:
            bundle = _extract_skills(
                result,
                max_skills=max_skills,
                memory_path=_naming_memory_path(base_dir),
            )
            if out_path:
                written_skills = write_skill_bundle(bundle, out_path / "skills")
                skill_files = {name: str(p) for name, p in written_skills.items()}
            skills_payload = [_skill_to_payload(sk, include_markdown=True) for sk in bundle.skills]

    return {
        "metadata": result.metadata.to_dict(),
        "method": result.method,
        "word_count": len(result.full_text.split()),
        "block_count": len(result.segments),
        "text": render_text(result),
        "markdown": render_markdown(result),
        "saved_files": saved_files,
        "skill_files": skill_files,
        "skill_count": len(skills_payload),
        "skills": skills_payload,
    }


@mcp.tool()
def scrape_webpage_to_skills(
    url: str,
    main_content_only: bool = True,
    start_page: int | None = None,
    end_page: int | None = None,
    include_skills: bool = True,
    max_skills: int = 0,
    save_to_library: bool = False,
) -> dict[str, Any]:
    """Scrape any public webpage, article, or PDF URL via Context.dev into clean Markdown, txt, JSON, and context-named .md skills.

    Requires CONTEXT_DEV_API_KEY in the server environment.

    Args:
        url: Public http/https webpage, article, docs, or PDF URL.
        main_content_only: Strip navigation/ads/footers on webpages (default: True).
        start_page: Optional 1-indexed start page for PDF URLs.
        end_page: Optional 1-indexed end page for PDF URLs.
        include_skills: Deterministically parse the Markdown into context-named .md skills (default: True).
        max_skills: Max number of skills (0 = all).
        save_to_library: Save to the local transcripts library (default: False).
    """
    base_dir = _default_transcripts_dir()
    with contextlib.redirect_stdout(sys.stderr):
        result = scrape_webpage_or_pdf(
            url,
            main_content_only=main_content_only,
            start_page=start_page,
            end_page=end_page,
        )
        folder_name = slugify(result.metadata.title or "webpage")
        out_dir = base_dir / folder_name
        saved_files: dict[str, str] = {}
        if save_to_library:
            written = write_outputs(result, out_dir, ["md", "txt", "json"])
            saved_files = {fmt: str(p) for fmt, p in written.items()}

        skills_list: list[dict[str, Any]] = []
        skill_files: dict[str, str] = {}
        index_markdown = ""
        if include_skills:
            bundle = _extract_skills(
                result,
                max_skills=max_skills,
                memory_path=_naming_memory_path(base_dir),
            )
            index_markdown = bundle.index_markdown
            skills_list = [_skill_to_payload(sk, include_markdown=True) for sk in bundle.skills]
            if save_to_library:
                written_skills = write_skill_bundle(bundle, out_dir / "skills")
                skill_files = {name: str(p) for name, p in written_skills.items()}

    return {
        "slug": folder_name,
        "metadata": result.metadata.to_dict(),
        "method": result.method,
        "word_count": len(result.full_text.split()),
        "txt": render_text(result),
        "md": render_markdown(result),
        "json": json.loads(render_json(result)),
        "skill_count": len(skills_list),
        "index_markdown": index_markdown,
        "skills": skills_list,
        "saved_files": saved_files,
        "skill_files": skill_files,
    }


@mcp.tool()
def list_library_transcripts(transcripts_dir: str | None = None) -> dict[str, Any]:
    """List all saved transcripts, folders, and pinned chats in the Video Transcriber library.

    Args:
        transcripts_dir: Optional path to the transcripts directory (defaults to VT_TRANSCRIPTS_DIR or ./transcripts).
    """
    from .web import _list_saved_transcripts, _load_org

    base_dir = Path(transcripts_dir).expanduser().resolve() if transcripts_dir else _default_transcripts_dir()
    items = _list_saved_transcripts(base_dir)
    org = _load_org(base_dir / ".library-organization.json")
    pinned_set = set(org["pinned"])
    assignments = org["assignments"]
    for item in items:
        slug = item["slug"]
        item["pinned"] = slug in pinned_set
        item["folder_id"] = assignments.get(slug)
        item["has_skills"] = (base_dir / slug / "skills" / "skills.json").exists()
    return {
        "transcripts_dir": str(base_dir),
        "count": len(items),
        "folders": org["folders"],
        "pinned": [s for s in org["pinned"] if any(it["slug"] == s for it in items)],
        "items": items,
    }


@mcp.tool()
def get_saved_transcript(
    slug: str,
    formats: list[str] | None = None,
    include_skills: bool = True,
    max_skills: int = 0,
    transcripts_dir: str | None = None,
) -> dict[str, Any]:
    """Fetch txt, md, json, srt, vtt, and/or skills for an already-transcribed video in the library.

    Args:
        slug: Transcript folder slug (from list_library_transcripts).
        formats: List of formats from ['txt', 'json', 'md', 'srt', 'vtt']. Defaults to ['txt', 'json', 'md'].
        include_skills: Include extracted skills (generates deterministically on demand if missing).
        max_skills: Max number of skills if generating on demand (0 = all).
        transcripts_dir: Optional transcripts directory path.
    """
    from .web import _read_saved_transcript, _safe_transcript_dir

    base_dir = Path(transcripts_dir).expanduser().resolve() if transcripts_dir else _default_transcripts_dir()
    target = _safe_transcript_dir(base_dir, slug)
    if target is None or not target.is_dir():
        raise FileNotFoundError(f"Saved transcript not found: {slug}")

    item = _read_saved_transcript(base_dir, slug)
    if item is None:
        raise FileNotFoundError(f"Saved transcript not found: {slug}")

    selected = [f.lower() for f in (formats or ["txt", "json", "md"])]
    out: dict[str, Any] = {
        "slug": slug,
        "metadata": item["metadata"],
        "method": item["method"],
        "language": item["language"],
        "word_count": item["word_count"],
        "segment_count": item["segment_count"],
    }
    raw_formats = item.get("formats") or {}
    for fmt in selected:
        if fmt == "json":
            try:
                out["json"] = json.loads(raw_formats.get("json") or "{}")
            except Exception:
                out["json"] = {}
        elif fmt in raw_formats:
            out[fmt] = raw_formats[fmt]

    if include_skills:
        bundle = load_skill_bundle(target / "skills")
        if bundle is None:
            res = load_transcript_result(target)
            bundle = _extract_skills(
                res,
                max_skills=max_skills,
                memory_path=_naming_memory_path(base_dir),
            )
            write_skill_bundle(bundle, target / "skills")
        out["skill_count"] = bundle.skill_count
        out["index_markdown"] = bundle.index_markdown
        out["skills"] = [_skill_to_payload(sk, include_markdown=True) for sk in bundle.skills]

    return out


@mcp.tool()
def search_library_transcripts(
    query: str,
    limit: int = 25,
    transcripts_dir: str | None = None,
) -> dict[str, Any]:
    """Search across all saved transcripts in the library and return timestamped matching snippets.

    Args:
        query: Search phrase or keyword.
        limit: Maximum number of matches to return (default: 25).
        transcripts_dir: Optional transcripts directory path.
    """
    from .web import _search_transcripts

    base_dir = Path(transcripts_dir).expanduser().resolve() if transcripts_dir else _default_transcripts_dir()
    results = _search_transcripts(base_dir, query, limit=max(1, min(limit, 100)))
    return {"query": query, "count": len(results), "results": results}


# Registry of tool callables & JSON Schemas exposed by both stdio MCP and Streamable HTTP /mcp
MCP_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "transcribe_and_extract_skills",
        "description": (
            "One-shot tool: transcribe any video URL (YouTube, Instagram Reel, .mp4, 1,000+ sites), "
            "local media file, or image, and immediately return plain text (txt), structured JSON (json), "
            "Markdown (md), and deterministic context-named skill .md files."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "description": "Video URL (YouTube, Instagram Reel, .mp4) or local file/image path."},
                "mode": {"type": "string", "enum": ["auto", "captions", "whisper"], "default": "auto"},
                "model_size": {"type": "string", "default": "turbo"},
                "language": {"type": ["string", "null"]},
                "allow_auto_captions": {"type": "boolean", "default": True},
                "formats": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["txt", "json", "md", "srt", "vtt"]},
                    "default": ["txt", "json", "md"],
                },
                "include_skills": {"type": "boolean", "default": True},
                "max_skills": {"type": "integer", "default": 0},
                "min_words_per_skill": {"type": "integer", "default": 110},
                "save_to_library": {"type": "boolean", "default": False},
                "save_to_dir": {"type": ["string", "null"]},
                "initial_prompt": {"type": ["string", "null"]},
            },
            "required": ["source"],
        },
    },
    {
        "name": "transcribe_video",
        "description": "Transcribe any video URL (YouTube, Instagram Reel, etc.) or local media file and return the transcript in md, txt, srt, vtt, or json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "mode": {"type": "string", "enum": ["auto", "captions", "whisper"], "default": "auto"},
                "model_size": {"type": "string", "default": "base"},
                "language": {"type": ["string", "null"]},
                "allow_auto_captions": {"type": "boolean", "default": True},
                "output_format": {"type": "string", "enum": ["md", "txt", "srt", "vtt", "json"], "default": "md"},
                "save_to_dir": {"type": ["string", "null"]},
                "initial_prompt": {"type": ["string", "null"]},
            },
            "required": ["source"],
        },
    },
    {
        "name": "get_video_info",
        "description": "Fetch metadata (title, channel, duration, upload date, extractor) for a video URL or local media file without transcribing.",
        "inputSchema": {
            "type": "object",
            "properties": {"source": {"type": "string"}},
            "required": ["source"],
        },
    },
    {
        "name": "save_transcript_files",
        "description": "Transcribe a video and save transcript files (md, txt, srt, vtt, json) and optional skills/ directly to disk.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "output_dir": {"type": "string"},
                "mode": {"type": "string", "enum": ["auto", "captions", "whisper"], "default": "auto"},
                "model_size": {"type": "string", "default": "base"},
                "language": {"type": ["string", "null"]},
                "allow_auto_captions": {"type": "boolean", "default": True},
                "formats": {"type": "array", "items": {"type": "string"}},
                "include_skills": {"type": "boolean", "default": False},
                "max_skills": {"type": "integer", "default": 0},
                "initial_prompt": {"type": ["string", "null"]},
            },
            "required": ["source", "output_dir"],
        },
    },
    {
        "name": "extract_skills_from_transcript",
        "description": "Deterministically parse a saved transcript directory or transcript.json into modular context-named skill .md files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "transcript_path": {"type": "string"},
                "output_dir": {"type": ["string", "null"]},
                "max_skills": {"type": "integer", "default": 0},
                "min_words_per_skill": {"type": "integer", "default": 110},
                "include_markdown": {"type": "boolean", "default": True},
            },
            "required": ["transcript_path"],
        },
    },
    {
        "name": "extract_text_and_skills_from_images",
        "description": "Run local OCR on one or more images or image URLs and parse into context-named skill .md files.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_sources": {"type": "array", "items": {"type": "string"}},
                "output_dir": {"type": ["string", "null"]},
                "language": {"type": ["string", "null"]},
                "generate_skills": {"type": "boolean", "default": True},
                "max_skills": {"type": "integer", "default": 0},
            },
            "required": ["image_sources"],
        },
    },
    {
        "name": "scrape_webpage_to_skills",
        "description": "Scrape any public webpage, article, or PDF URL via Context.dev into clean Markdown, txt, JSON, and deterministic context-named skill .md files (requires server CONTEXT_DEV_API_KEY).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http/https webpage or PDF URL."},
                "main_content_only": {"type": "boolean", "default": True},
                "start_page": {"type": ["integer", "null"]},
                "end_page": {"type": ["integer", "null"]},
                "include_skills": {"type": "boolean", "default": True},
                "max_skills": {"type": "integer", "default": 0},
                "save_to_library": {"type": "boolean", "default": False},
            },
            "required": ["url"],
        },
    },
    {
        "name": "list_library_transcripts",
        "description": "List all saved transcripts, folders, and pinned chats in the Video Transcriber library.",
        "inputSchema": {
            "type": "object",
            "properties": {"transcripts_dir": {"type": ["string", "null"]}},
        },
    },
    {
        "name": "get_saved_transcript",
        "description": "Immediately retrieve txt, md, json, srt, vtt, and deterministic skills for an already-transcribed video by slug.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "slug": {"type": "string"},
                "formats": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["txt", "json", "md", "srt", "vtt"]},
                    "default": ["txt", "json", "md"],
                },
                "include_skills": {"type": "boolean", "default": True},
                "max_skills": {"type": "integer", "default": 0},
                "transcripts_dir": {"type": ["string", "null"]},
            },
            "required": ["slug"],
        },
    },
    {
        "name": "search_library_transcripts",
        "description": "Search across all saved transcripts in the library and return timestamped matching snippets.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 25},
                "transcripts_dir": {"type": ["string", "null"]},
            },
            "required": ["query"],
        },
    },
]

MCP_TOOL_HANDLERS: dict[str, Any] = {
    "transcribe_and_extract_skills": transcribe_and_extract_skills,
    "transcribe_video": transcribe_video,
    "get_video_info": get_video_info,
    "save_transcript_files": save_transcript_files,
    "extract_skills_from_transcript": extract_skills_from_transcript,
    "extract_text_and_skills_from_images": extract_text_and_skills_from_images,
    "scrape_webpage_to_skills": scrape_webpage_to_skills,
    "list_library_transcripts": list_library_transcripts,
    "get_saved_transcript": get_saved_transcript,
    "search_library_transcripts": search_library_transcripts,
}


def dispatch_mcp_tool(
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    default_transcripts_dir: Path | None = None,
) -> Any:
    """Execute a registered MCP tool by name (used by Streamable HTTP /mcp)."""
    fn = MCP_TOOL_HANDLERS.get(name)
    if fn is None:
        raise KeyError(f"Unknown tool: {name}")
    kwargs = dict(arguments or {})
    if default_transcripts_dir is not None and name in {
        "list_library_transcripts",
        "get_saved_transcript",
        "search_library_transcripts",
    }:
        kwargs.setdefault("transcripts_dir", str(default_transcripts_dir))
    return fn(**kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="video-transcriber-mcp",
        description="Run the Video Transcriber MCP server.",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
        help="MCP transport to use. Defaults to stdio.",
    )
    args = parser.parse_args(argv)
    mcp.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
