from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from .formatters import write_outputs
from .sources import slugify
from .transcribers import transcribe_video

ALL_FORMATS = ("md", "txt", "srt", "json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribe",
        description="Transcribe any video URL (YouTube, Vimeo, Loom, X, etc.) or local video/audio file.",
    )
    parser.add_argument(
        "source",
        help="Video URL (YouTube or any yt-dlp supported site) or local video/audio file path.",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=("auto", "captions", "whisper"),
        default="auto",
        help=(
            "Transcription strategy: 'auto' uses captions when available and falls back to Whisper "
            "(default); 'captions' only fetches existing captions; 'whisper' always transcribes "
            "locally with Faster-Whisper."
        ),
    )
    parser.add_argument(
        "--model",
        default="base",
        help="Faster-Whisper model size (e.g. tiny, base, small, turbo, distil-large-v3, medium, large-v3). Default: base.",
    )
    parser.add_argument(
        "-l",
        "--language",
        default=None,
        help="Preferred language code (e.g. en, es, fr). Auto-detected when omitted.",
    )
    parser.add_argument(
        "--no-auto-captions",
        action="store_true",
        help="Ignore auto-generated captions (prefer manual captions or fall back to Whisper).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write transcript files. Defaults to ./transcripts/<video-slug>/.",
    )
    parser.add_argument(
        "-f",
        "--formats",
        default="md,txt,srt,json",
        help="Comma-separated output formats from: md, txt, srt, json. Default: md,txt,srt,json.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Faster-Whisper device ('auto', 'mps', 'cuda', 'cpu'). Default: auto (MPS/CUDA if available).",
    )
    parser.add_argument(
        "--compute-type",
        default="auto",
        help="Faster-Whisper compute type ('auto', 'float16', 'int8', 'float32'). Default: auto.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=2,
        help="Beam size for Faster-Whisper decoding. Default: 2.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for BatchedInferencePipeline (set to 1 for sequential decoding). Default: 8.",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Save downloaded/extracted audio inside the output directory when using Whisper.",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress progress logs on stderr.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    formats = [f.strip().lower() for f in args.formats.split(",") if f.strip()]
    invalid = [f for f in formats if f not in ALL_FORMATS]
    if invalid:
        parser.error(f"Invalid format(s): {', '.join(invalid)}. Choose from: {', '.join(ALL_FORMATS)}")

    log = (lambda _msg: None) if args.quiet else (lambda msg: print(msg, file=sys.stderr))

    keep_audio_dir: Path | None = None
    staged_audio_dir: Path | None = None
    if args.keep_audio:
        if args.output_dir:
            keep_audio_dir = args.output_dir.expanduser().resolve()
        else:
            staged_audio_dir = Path(tempfile.mkdtemp(prefix="vt-keep-audio-"))
            keep_audio_dir = staged_audio_dir

    try:
        result = transcribe_video(
            args.source,
            mode=args.mode,
            model_size=args.model,
            language=args.language,
            allow_auto_captions=not args.no_auto_captions,
            device=args.device,
            compute_type=args.compute_type,
            beam_size=args.beam_size,
            batch_size=args.batch_size,
            keep_audio_dir=keep_audio_dir,
            log=log,
        )

        if args.output_dir:
            out_dir = args.output_dir.expanduser().resolve()
        else:
            slug = slugify(result.metadata.title)
            vid = result.metadata.video_id
            vid_suffix = f"-{vid}" if vid and slugify(vid) != slug else ""
            out_dir = Path.cwd() / "transcripts" / f"{slug}{vid_suffix}"

        written = write_outputs(result, out_dir, formats)

        if staged_audio_dir and staged_audio_dir.exists():
            for audio_file in staged_audio_dir.iterdir():
                shutil.move(str(audio_file), str(out_dir / audio_file.name))
    finally:
        if staged_audio_dir and staged_audio_dir.exists():
            shutil.rmtree(staged_audio_dir, ignore_errors=True)

    log("\nSaved transcript files:")
    for fmt, path in written.items():
        log(f"  [{fmt}] {path}")

    print(str(written.get("md") or next(iter(written.values()))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
