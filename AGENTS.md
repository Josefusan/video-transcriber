# Video Transcriber — Agent & Codebase Memory

Permanent engineering conventions and user preferences for this repository:

## 1. Contextual Skill Auto-Naming (Always On)
- **Never emit generic `SKILL.md` or raw timestamp/screenshot filenames** (e.g., `screenshot-2026-...`) for extracted skills.
- Always use the codebase's proprietary deterministic auto-namer (`src/video_transcriber/skills.py`) to name every skill `.md` file from the actual context of each photo, slide, or video topic (e.g., `build-a-list-of-500-owners.md`, `answer-him-within-5-minutes.md`).
- Strip generic camera/OS screenshot names (`screenshot-*`, `IMG_*`, `DSC_*`, ISO timestamps) and detect repeated running page banners (e.g., deck headers repeated across slides) so each image gets its own unique contextual title and `<context-slug>.md` filename.
- Persist user manual renames and naming preferences in `transcripts/.skill-naming-memory.json` (gitignored) via `record_naming_memory()`, and automatically re-apply learned mappings on subsequent runs.
- Preserve all user renames on disk (`skills.json` + `<slug>/<filename>`), in single-skill `.md` downloads, and in `.zip` bundle downloads.

## 2. Unlimited Multi-Image & Media Support
- Never cap uploaded image counts or extracted skill counts (`max_files=100_000`, `max_skills=0` = All).
- Keep all submitted images in `transcripts/<slug>/images/` (gitignored) for gallery preview and run local Apple Vision OCR (Tesseract fallback) in parallel.

## 3. Sidebar Folders & Pinned Chats
- Persist sidebar folders (id, name, collapsed state), pinned chat order, and transcript-to-folder assignments in `transcripts/.library-organization.json` (gitignored).
- Deleting a folder must only unassign its transcripts—never delete the transcripts themselves.
- Keep internal sidebar drag-and-drop (`application/x-vt-slug`) isolated from whole-window file drag-and-drop so moving chats into folders never triggers the full-window file-drop inversion overlay.

## 4. Privacy, Verification & Persistent Service
- Never commit personal transcripts, audio, videos, screenshots, `.skill-naming-memory.json`, or `.library-organization.json` (all excluded via `.gitignore` inside `transcripts/`).
- Always verify changes with `uv run ruff check .`, `uv run pytest`, and `node --check` on the inline UI script before committing or restarting the persistent LaunchAgent (`com.josefusan.video-transcriber-ui`).
- See [MEMORY.md](MEMORY.md) for architecture/pitfalls and [HANDOFF.md](HANDOFF.md) for service management and session continuity.
