# Video Transcriber

[![CI](https://github.com/Josefusan/video-transcriber/actions/workflows/ci.yml/badge.svg)](https://github.com/Josefusan/video-transcriber/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![MCP Server](https://img.shields.io/badge/MCP-compatible-purple.svg)](#mcp-server)

Universal open-source **CLI**, **Local Web GUI**, **Python library**, and **MCP server** for transcribing **any** video—YouTube URLs, 1,000+ sites supported by `yt-dlp` (Vimeo, Loom, X/Twitter, TikTok, Wistia, Twitch, etc.), or local video/audio files (`.mp4`, `.mov`, `.mkv`, `.mp3`, `.wav`, `.m4a`).

100% local and free—no paid API keys required.

## Features

- **Smart multi-strategy transcription (`--mode`):**
  - `auto` *(default)*: Uses manual captions when available, falls back to auto-generated captions, and automatically downloads audio + runs local **Faster-Whisper** if no captions exist.
  - `whisper`: Always downloads/extracts audio via `yt-dlp`/`ffmpeg` and transcribes locally with **Faster-Whisper** (VAD silence filtering, clean punctuation, works on any URL or local file).
  - `captions`: Only fetches existing captions/subtitles (fastest).
- **Clean multi-format output:** Generates timestamped Markdown (`transcript.md`), plain text (`transcript.txt`), 42-col CJK-aware SubRip (`transcript.srt`) and WebVTT (`transcript.vtt`), and structured JSON (`transcript.json`).
- **Deterministic Video & Image → Agent Skills (`transcribe-skills`):** Zero-LLM topic parser (spoken/visual heading cues + TextTiling TF-IDF valleys) with a contextual auto-namer that splits any video transcript or OCR'd image/slide deck into modular `<context-slug>.md` packages with YAML frontmatter, workflows, rules, tools/metrics, persistent naming memory, inline/batch renaming, and per-skill `.md` or `.zip` export.
- **Local Image OCR (Apple Vision + Tesseract):** Extract layout-ordered text and topic skills from unlimited screenshots, infographics, slide decks, image URLs, multi-image drops, or `⌘V` clipboard paste, with parallel OCR and saved image galleries.
- **High-performance local Whisper engine:** Batched inference (`BatchedInferencePipeline`), Apple Silicon P-core sizing + MPS GPU auto-detection, concurrent model load + cancelable `ffmpeg` decode, 5-minute idle-evicting model cache, custom vocabulary prompt (`--prompt`), and quiet-stretch hallucination filtering.
- **Bencho × Vein Local Web Studio:** Launch `uv run video-transcriber-ui --open` for a monochrome + crimson-when-alive studio UI featuring a collapsible frosted sidebar with **folders** (drag-and-drop + move menu) and **pinned chats**, cross-transcript snippet search (`⌘⇧F`), one-click browser mic recording, synced click-to-seek audio playback with a Living Crimson Vein scrubber/waveform hairline, inline rename with `⌘Z` undo, `⌘,` settings popover, `Skills` tab with inline/batch renaming + `.md`/`.zip` download, and whole-window drag-and-drop / `⌘V` image paste.
- **Built-in MCP server:** Expose `get_video_info`, `transcribe_video`, and `save_transcript_files` directly to Claude Desktop, Claude Code, Cursor, or any Model Context Protocol client.

## Prerequisites

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** (recommended) or `pip`
- **[ffmpeg](https://ffmpeg.org/)** installed on your `PATH` (required for local Whisper transcription and audio extraction):
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt install ffmpeg`
  - Windows: `winget install Gyan.FFmpeg`

## Installation

```bash
git clone https://github.com/Josefusan/video-transcriber.git
cd video-transcriber
uv sync
```

Or run directly without cloning via `uvx`:

```bash
uvx --from git+https://github.com/Josefusan/video-transcriber transcribe "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```

## CLI Usage

```bash
# Transcribe a YouTube video (auto mode: captions if available, else local Whisper)
uv run transcribe "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

# Force local Faster-Whisper transcription (works on any URL or local media file)
uv run transcribe "https://vimeo.com/123456789" --mode whisper --model small

# Skip auto-generated captions (use manual captions only, otherwise fall back to Whisper)
uv run transcribe "https://www.youtube.com/watch?v=dQw4w9WgXcQ" --no-auto-captions --model base

# Transcribe a local video or audio file
uv run transcribe /path/to/recording.mp4 --model small

# Custom output directory and specific formats
uv run transcribe "https://www.youtube.com/watch?v=dQw4w9WgXcQ" -o ./my-notes -f md,txt
```

By default, transcripts are saved to `./transcripts/<video-slug>/` (which is gitignored).

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `-m, --mode` | `auto` | `auto`, `captions`, or `whisper` |
| `--model` | `base` | Faster-Whisper model (`tiny`, `base`, `small`, `medium`, `large-v3`, `distil-large-v3`) |
| `-l, --language` | auto | Preferred ISO language code (e.g. `en`, `es`, `fr`) |
| `--no-auto-captions` | off | Ignore auto-generated captions and fall back to Whisper |
| `-o, --output-dir` | `./transcripts/<slug>/` | Output directory |
| `-f, --formats` | `md,txt,srt,json` | Comma-separated output formats |
| `--device` | `auto` | Faster-Whisper device (`auto`, `cpu`, `cuda`, `mps`) |
| `--compute-type` | `auto` | Compute type (`auto`, `int8`, `float16`, `float32`) |
| `--beam-size` | `5` | Beam size for Whisper decoding |
| `--keep-audio` | off | Retain downloaded/extracted audio in the output folder |
| `-q, --quiet` | off | Suppress progress output on stderr |

## Local Web GUI

Launch the local studio interface in your browser:

```bash
uv run video-transcriber-ui --open
```

By default it listens on `http://127.0.0.1:8420` (customize with `--port` or `--transcripts-dir`). Features include:
- Paste any YouTube, `.mp4`, or `yt-dlp` URL—or drag-and-drop a local video/audio file.
- Live parameter controls (strategy, Faster-Whisper model, language, auto-captions toggle) and real-time progress streaming via SSE.
- Built-in transcript library, live search with match highlighting, light/dark mode, and one-click copy/download for `.md`, `.txt`, `.srt`, and `.json`.

## 24/7 Cloud Deployment (Railway / Docker)

The repo includes a production [`Dockerfile`](Dockerfile) (`ffmpeg`, `tesseract-ocr`, `faster-whisper`) and [`railway.toml`](railway.toml) with optional password protection (`VT_ACCESS_PASSWORD`):

1. Create a new **Railway** project → **Deploy from GitHub repo** → select `Josefusan/video-transcriber` (Railway auto-detects `Dockerfile` and `railway.toml`).
2. Attach a **Persistent Volume** mounted at `/data` (persists `/data/transcripts`, folders, pins, naming memory, and cached Whisper models in `/data/hf-cache`).
3. In Railway **Variables**, set `VT_ACCESS_PASSWORD=<your-password>` to protect your public URL with a sign-in gate (leave unset locally for zero-friction access).
4. In Railway **Settings → Networking**, click **Generate Domain** for your permanent HTTPS URL.

## MCP Server

`video-transcriber` ships with a Model Context Protocol (MCP) server (`video-transcriber-mcp`) over `stdio` (as well as `streamable-http` and `sse`).

### Exposed MCP Tools

| Tool | Description |
| --- | --- |
| `get_video_info` | Fetch video metadata (title, channel, duration, upload date, extractor) without transcribing. |
| `transcribe_video` | Transcribe any video URL or local media file and return the transcript (`md`, `txt`, `srt`, or `json`) plus metadata. Optionally save to disk. |
| `save_transcript_files` | Transcribe a video and write `md`/`txt`/`srt`/`json` files to a target directory without returning the full text inline (ideal for long videos). |

### MCP Client Configuration

#### Using `uv` with a local clone

Add this to your MCP client config (Claude Desktop `claude_desktop_config.json`, Cursor `.cursor/mcp.json`, Claude Code, etc.):

```json
{
  "mcpServers": {
    "video-transcriber": {
      "command": "uv",
      "args": [
        "--directory",
        "/ABSOLUTE/PATH/TO/video-transcriber",
        "run",
        "video-transcriber-mcp"
      ]
    }
  }
}
```

#### Zero-install via `uvx`

```json
{
  "mcpServers": {
    "video-transcriber": {
      "command": "uvx",
      "args": [
        "--from",
        "git+https://github.com/Josefusan/video-transcriber",
        "video-transcriber-mcp"
      ]
    }
  }
}
```

#### Claude Code CLI

```bash
claude mcp add video-transcriber -- uv --directory /ABSOLUTE/PATH/TO/video-transcriber run video-transcriber-mcp
```

## Python Library Usage

```python
from video_transcriber import transcribe_video

result = transcribe_video(
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    mode="auto",
    model_size="base",
)
print(result.metadata.title)
print(result.full_text)
```

## Development

```bash
uv sync --all-groups
uv run ruff check .
uv run pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

MIT License — see [LICENSE](LICENSE).
