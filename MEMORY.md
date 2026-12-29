# Video Transcriber — Project Memory

Durable engineering decisions, invariants, known pitfalls, and user preferences for `video-transcriber`.

---

## 1. Core User Preferences
- **Design aesthetic:** Bencho × Vein minimalist monochrome studio (`--paper`, `--ink`, `--quiet`, `--line`, `--fill`, `--haze`). Reserve `--red` **strictly** for live/active states (recording, transcribing, active playback scrubber). Keep folders, pins, badges, and buttons crisp monochrome.
- **Contextual Skill Auto-Naming (non-negotiable):**
  - Never name extracted skill files generic `SKILL.md` or raw OS/camera screenshot names (`screenshot-2026-...`, `IMG_*`, `DSC_*`).
  - Always derive `<context-slug>.md` deterministically from each image/slide/topic's actual content via `src/video_transcriber/skills.py`.
  - Strip repeated running page banners across slide decks so each slide gets its own distinct topic title and filename.
  - Honor and persist manual renames in `transcripts/.skill-naming-memory.json` (`record_naming_memory()`), and preserve custom names across `skills.json`, single `.md` downloads, and `.zip` downloads.
- **Unlimited multi-image & skill support:** Never impose arbitrary caps on image uploads (`max_files=100_000`) or skill count (`max_skills=0` = All).
- **Sidebar organization:** Support collapsible folders (create, rename, delete without deleting transcripts, drag-and-drop + move popover) and pinned chats (top Pinned section + reader header pin toggle), persisted locally in `transcripts/.library-organization.json`.
- **Perpetual local uptime:** Keep `http://127.0.0.1:8420/` running persistently via macOS LaunchAgent `com.josefusan.video-transcriber-ui` (`RunAtLoad=true`, `KeepAlive=true`, `ThrottleInterval=3`).
- **Open-source privacy:** `Josefusan/video-transcriber` is a **public MIT repo**. Never commit personal transcripts, screenshots, videos, audio, `.skill-naming-memory.json`, or `.library-organization.json` (all live inside gitignored `transcripts/`).

---

## 2. Architecture & Persistence Map
- **Engine:** `src/video_transcriber/transcribers.py`, `sources.py`, `formatters.py`, `models.py`
- **Image OCR:** `src/video_transcriber/ocr.py` (compiled native macOS Apple Vision binary cached in `~/.cache/video-transcriber/vision-ocr-*`, Tesseract fallback)
- **Skills Parser & Auto-Namer:** `src/video_transcriber/skills.py`
- **Web Backend & API:** `src/video_transcriber/web.py` (Starlette + Uvicorn)
  - `GET /api/transcripts` returns `items` (annotated with `pinned` & `folder_id`), `folders`, and `pinned` order.
  - `PATCH /api/transcripts/{slug}` accepts any combination of `title`, `pinned`, `folder_id`.
  - `POST /api/folders`, `PATCH /api/folders/{folder_id}`, `DELETE /api/folders/{folder_id}` manage persistent folders.
- **Web Frontend:** `src/video_transcriber/static/index.html` (single-file Tailwind + vanilla JS Studio)
- **CLI & MCP:** `src/video_transcriber/cli.py`, `src/video_transcriber/mcp_server.py`
- **Tests:** `tests/test_video_transcriber.py` (20 tests covering transcription, OCR, contextual skill auto-naming, naming memory, web routes, folders & pinning, and MCP tools)

---

## 3. Known Technical Pitfalls (Avoid Regressions)
1. **`mlx` wheel incompatibility on macOS 14 arm64:** Do not switch to `mlx-whisper`; stay on `faster-whisper` (CTranslate2).
2. **`faster-whisper==1.2.1` + `av==19.1.0`:** Always decode audio via `ffmpeg` into a 16 kHz mono `float32` NumPy array before passing to `WhisperModel.transcribe` (avoids PyAV `metadata_errors` TypeError).
3. **MPS `float16` outside interactive Metal context:** `ctranslate2.get_supported_compute_types("mps")` returns only `{'float32'}` in non-Metal contexts; `detect_best_device()` must require `"float16" in mps_types` before auto-selecting MPS, falling back cleanly to `cpu/int8` + `BatchedInferencePipeline`.
4. **Internal sidebar drag vs. whole-window file drop:** `initWholeWindowDrag()` must ignore internal sidebar drags (`!state.draggingSlug && !types.includes('application/x-vt-slug')`) so dragging a chat into a folder never triggers the full-window file-drop theme inversion.
5. **HTML inline attribute quoting:** Never interpolate arbitrary strings with `JSON.stringify(...)` inside `onclick="..."`; always index into JS arrays (`state.library[idx]`, `state.folders[fIdx]`).
6. **Starlette 1.11 ASGI `FileResponse` tests:** In synthetic ASGI tests, `receive()` must send the request body once and then `await done_event.wait()` (never loop `http.request` or immediately return `http.disconnect`).
7. **Gliding sidebar pill (`#sidebar-pill`):** Compute vertical/horizontal coordinates with `getBoundingClientRect()` relative to `#sidebar-list-inner` (not `offsetTop`) so nested folder items align cleanly.
