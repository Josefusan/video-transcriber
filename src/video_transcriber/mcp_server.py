from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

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
from .skills import load_transcript_result, write_skill_bundle
from .sources import get_video_metadata
from .transcribers import transcribe_video as _transcribe_video

mcp = MCPServer(
    name="video-transcriber",
    title="Video Transcriber",
    description=(
        "Transcribe any video URL (YouTube, Vimeo, Loom, X, TikTok, 1,000+ yt-dlp sites) "
        "or local video/audio file using captions or local Faster-Whisper."
    ),
    version="0.1.0",
)


def _stderr_log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


@mcp.tool()
def get_video_info(source: str) -> dict[str, Any]:
    """Fetch metadata for a video URL or local video/audio file without transcribing it.

    Args:
        source: Video URL (YouTube or any yt-dlp supported site) or local media file path.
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
    """Transcribe any video URL or local video/audio file and return the transcript.

    Args:
        source: Video URL (YouTube, Vimeo, Loom, X, etc.) or local video/audio file path.
        mode: 'auto' uses existing captions when available and falls back to Whisper;
              'captions' only fetches existing captions; 'whisper' always transcribes locally.
        model_size: Faster-Whisper model size (tiny, base, small, medium, large-v3, distil-large-v3).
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
    initial_prompt: str | None = None,
) -> dict[str, Any]:
    """Transcribe a video and save transcript files to disk without returning full text inline.

    Useful for long videos when you want files saved on disk (md, txt, srt, vtt, json)
    rather than streaming the entire transcript into context.

    Args:
        source: Video URL or local video/audio file path.
        output_dir: Directory where transcript files will be written.
        mode: 'auto', 'captions', or 'whisper'.
        model_size: Faster-Whisper model size (default: 'base').
        language: Optional language code (e.g. 'en').
        allow_auto_captions: Whether to accept auto-generated captions before falling back to Whisper.
        formats: List of formats to write from ['md', 'txt', 'srt', 'vtt', 'json']. Defaults to all five.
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

    return {
        "metadata": result.metadata.to_dict(),
        "method": result.method,
        "language": result.language,
        "model": result.model,
        "segment_count": len(result.segments),
        "word_count": len(result.full_text.split()),
        "saved_files": {fmt: str(path) for fmt, path in written.items()},
    }


@mcp.tool()
def extract_skills_from_transcript(
    transcript_path: str,
    output_dir: str | None = None,
    max_skills: int = 8,
    min_words_per_skill: int = 110,
) -> dict[str, Any]:
    """Deterministically parse a saved video transcript into modular topic-based SKILL.md files.

    Uses zero-LLM discourse transition detection + TextTiling TF-IDF topic segmentation
    to split a video transcript into distinct topic skills with YAML frontmatter,
    workflows, rules/guardrails, referenced tools/metrics, and timestamped excerpts.

    Args:
        transcript_path: Path to a transcript directory (containing transcript.json) or transcript.json file.
        output_dir: Optional directory to write skills into. Defaults to <transcript_dir>/skills.
        max_skills: Maximum number of topic skills to generate (1-15, default: 8).
        min_words_per_skill: Minimum words per topic skill (default: 110).
    """
    with contextlib.redirect_stdout(sys.stderr):
        src = Path(transcript_path).expanduser().resolve()
        result = load_transcript_result(src)
        bundle = _extract_skills(
            result,
            max_skills=max_skills,
            min_words_per_skill=min_words_per_skill,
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
        "skills": [
            {
                "slug": sk.slug,
                "title": sk.title,
                "description": sk.description,
                "time_range": f"{sk.start_formatted}-{sk.end_formatted}",
                "word_count": sk.word_count,
                "keywords": sk.keywords,
            }
            for sk in bundle.skills
        ],
    }


@mcp.tool()
def extract_text_and_skills_from_images(
    image_sources: list[str],
    output_dir: str | None = None,
    language: str | None = None,
    generate_skills: bool = True,
    max_skills: int = 8,
) -> dict[str, Any]:
    """Run local OCR (Apple Vision / Tesseract) on one or more images or image URLs, and optionally parse into topic SKILL.md files.

    Args:
        image_sources: List of local image paths (.png, .jpg, .webp, .heic, etc.) or direct image URLs.
        output_dir: Optional directory to save extracted text (md, txt, json) and skills/.
        language: Optional language code (e.g. 'en'). Auto-detected if omitted.
        generate_skills: Whether to deterministically parse the extracted text into topic SKILL.md files.
        max_skills: Maximum number of topic skills to generate (default: 8).
    """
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
            bundle = _extract_skills(result, max_skills=max_skills)
            if out_path:
                written_skills = write_skill_bundle(bundle, out_path / "skills")
                skill_files = {name: str(p) for name, p in written_skills.items()}
            skills_payload = [
                {
                    "slug": sk.slug,
                    "title": sk.title,
                    "description": sk.description,
                    "keywords": sk.keywords,
                    "markdown": sk.markdown,
                }
                for sk in bundle.skills
            ]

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="video-transcriber-mcp",
        description="Run the Video Transcriber MCP server.",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "sse", "streamable-http"),
        default="stdio",
        help="MCP transport protocol. Default: stdio.",
    )
    args = parser.parse_args(argv)
    mcp.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
