# Contributing to Video Transcriber

Contributions are welcome! Here is how to get set up locally.

## Local Setup

```bash
git clone https://github.com/Josefusan/video-transcriber.git
cd video-transcriber
uv sync --all-groups
```

Make sure `ffmpeg` is installed on your `PATH`.

## Running Checks

Before opening a pull request, run the linter and test suite:

```bash
uv run ruff check .
uv run pytest
```

## Pull Requests

1. Fork the repository and create a feature branch (`git checkout -b feat/my-feature`).
2. Keep changes focused and add unit tests for new behavior.
3. Never commit personal transcripts, audio, or video files (the `.gitignore` excludes `transcripts/` and common media extensions).
4. Open a pull request describing what changed and why.
