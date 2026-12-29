# Video Transcriber — Session Handoff

**Last Updated:** 2026-12-28
**Repository:** `https://github.com/Josefusan/video-transcriber` (`main`, MIT License)
**Local Path:** `/Users/josephclark/.gemini/antigravity/scratch/cold-email-outbound/video-transcriber`
**Live Local Studio:** `http://127.0.0.1:8420/`

---

## 1. Current State Summary

Everything built in this session is implemented, verified (20/20 unit tests passing, `ruff check` clean, inline JS validated with `node --check`), pushed to GitHub (`Josefusan/video-transcriber`), and running continuously in the background via a macOS `launchd` LaunchAgent.

### Shipped Capabilities
1. **Universal Video & Audio Transcription Engine** ([`transcribers.py`](src/video_transcriber/transcribers.py), [`sources.py`](src/video_transcriber/sources.py), [`formatters.py`](src/video_transcriber/formatters.py)):
   - Supports YouTube, 1,000+ `yt-dlp` sites, direct `.mp4`/media URLs, and local video/audio files.
   - `auto` / `captions` / `whisper` modes with `faster-whisper` `BatchedInferencePipeline` (`batch_size=8`, `beam_size=2`), Apple Silicon P-core thread sizing, safe MPS FP16 detection with `cpu/int8` fallback, 5-min idle-evicting `ModelCache`, concurrent model load + cancelable `ffmpeg` decode, custom vocabulary prompt, and hallucination guard.
   - Multi-format exports: `.md`, `.txt`, 42-col CJK-aware `.srt`, `.vtt`, and `.json`.
2. **Unlimited Local Image OCR** ([`ocr.py`](src/video_transcriber/ocr.py)):
   - Compiled native macOS Apple Vision helper (`VNRecognizeTextRequest`, cached in `~/.cache/video-transcriber/vision-ocr-*`) with Tesseract fallback.
   - Layout-aware reading-order reconstruction, parallel multi-image OCR, unlimited staging tray (`max_files=100_000`), `⌘V` screenshot paste, image URLs, and saved `images/` gallery per transcript.
3. **Deterministic Context-Aware Video/Image → Skills Engine** ([`skills.py`](src/video_transcriber/skills.py)):
   - Zero-LLM topic segmentation (spoken/visual heading cues + TextTiling TF-IDF valleys).
   - Proprietary contextual auto-namer strips raw screenshot/camera filenames and running page banners, naming every file `<context-slug>.md` (never generic `SKILL.md`).
   - Inline & batch **Rename All**, per-skill `.md` and full `.zip` downloads, plus persistent naming memory (`transcripts/.skill-naming-memory.json`).
4. **Bencho × Vein Local Web Studio** ([`web.py`](src/video_transcriber/web.py), [`static/index.html`](src/video_transcriber/static/index.html)):
   - Monochrome palette + crimson reserved strictly for live recording/transcribing/playback.
   - Collapsible `264px` frosted sidebar with **Folders** (create, collapse/expand, inline rename, delete without deleting transcripts, drag-and-drop & move popover) and **Pinned Chats** (pin from sidebar hover or active transcript header), persisted in `transcripts/.library-organization.json`.
   - Cross-transcript snippet search (`⌘⇧F`), in-transcript search (`⌘F` / `/`), browser mic recorder, synced click-to-seek audio playback with Living Crimson Vein scrubber/waveform canvas, inline transcript rename with `⌘Z` undo, and live SSE progress console.
5. **CLI & MCP Server** ([`cli.py`](src/video_transcriber/cli.py), [`mcp_server.py`](src/video_transcriber/mcp_server.py)):
   - CLI entrypoints: `transcribe`, `transcribe-skills`, `video-transcriber-ui`, `video-transcriber-mcp`.
   - MCP tools: `get_video_info`, `transcribe_video`, `save_transcript_files`, `extract_video_skills`.

---

## 2. Perpetual Background Service (macOS LaunchAgent)

The Web Studio runs persistently via macOS `launchd` (superior to cron for a local web server because it launches automatically at login and restarts immediately within 3 seconds on any crash):

- **Plist:** `~/Library/LaunchAgents/com.josefusan.video-transcriber-ui.plist`
- **Label:** `com.josefusan.video-transcriber-ui`
- **Settings:** `RunAtLoad=true`, `KeepAlive=true`, `ThrottleInterval=3`, `LimitLoadToSessionType=Aqua`
- **Endpoint:** `http://127.0.0.1:8420/`
- **Logs:** `~/Library/Logs/video-transcriber-ui.log` and `~/Library/Logs/video-transcriber-ui.error.log`

### Service Management Commands
```bash
# Check status & health
launchctl print gui/$(id -u)/com.josefusan.video-transcriber-ui | grep -E "state =|pid ="
curl -sSf http://127.0.0.1:8420/api/health

# Restart after code edits
launchctl kickstart -k gui/$(id -u)/com.josefusan.video-transcriber-ui

# Stop / unload
launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.josefusan.video-transcriber-ui.plist

# Re-load
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.josefusan.video-transcriber-ui.plist
```

---

## 3. Verification Checklist (Before Every Push or Restart)

```bash
cd /Users/josephclark/.gemini/antigravity/scratch/cold-email-outbound/video-transcriber

# 1. Verify inline JS syntax in static/index.html
python3 -c "import re, subprocess, tempfile, pathlib; html = pathlib.Path('src/video_transcriber/static/index.html').read_text(); m = re.findall(r'<script>([\s\S]*?)</script>', html); p = pathlib.Path(tempfile.mktemp(suffix='.js')); p.write_text('\n'.join(m)); subprocess.run(['node', '--check', str(p)], check=True); p.unlink(); print('JS OK')"

# 2. Lint & unit tests
uv run ruff check .
uv run pytest -v

# 3. Verify zero personal files tracked before pushing
git status -s
```

---

## 4. Privacy & Git Hygiene

- All personal data lives under `transcripts/` (gitignored): saved transcripts, audio/images, `transcripts/.skill-naming-memory.json`, and `transcripts/.library-organization.json`.
- **Never** commit anything inside `transcripts/` to the public `Josefusan/video-transcriber` repository.
- Parent workspace `/Users/josephclark/.gemini/antigravity/scratch/cold-email-outbound` is a separate private Git repo (`Josefusan/cold-email-optimized-playbook`) that ignores `video-transcriber/`.

---

## 5. Suggested Next Steps (Next Session)

- Optional: Add keyboard shortcut to toggle Pin (`P`) or create Folder (`⇧N`) when not typing.
- Optional: Add folder drag-reordering and bulk multi-select move/delete in the sidebar.
- Optional: Add MCP tool for searching saved local transcripts or listing/exporting skills directly from `transcripts/`.
- Optional: Add direct export of generated skills straight into `~/.gemini/config/skills/` or `.claude/skills/` from the Web Studio UI.
