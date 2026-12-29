from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    Response,
    StreamingResponse,
)
from starlette.routing import Route

from .formatters import (
    format_timestamp,
    render_json,
    render_markdown,
    render_srt,
    render_text,
    write_outputs,
)
from .models import TranscriptSegment
from .sources import get_video_metadata, slugify
from .transcribers import TranscriptionCancelled, detect_best_device, transcribe_video

_STATIC_DIR = Path(__file__).parent / "static"
_SAFE_SLUG_RE = re.compile(r"^[a-zA-Z0-9._-]+$")
_PROGRESS_RE = re.compile(r"Whisper progress:\s*(\d+)%")


@dataclass
class JobState:
    id: str
    source_label: str
    mode: str
    model: str
    status: str = "queued"  # queued | running | completed | cancelled | error
    stage: str = "Queued"
    progress: int = 0
    speed_x: float | None = None
    eta_seconds: float | None = None
    logs: list[str] = field(default_factory=list)
    live_segments: list[dict[str, Any]] = field(default_factory=list)
    slug: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = field(
        default_factory=list
    )

    def snapshot(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source_label": self.source_label,
            "mode": self.mode,
            "model": self.model,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "speed_x": self.speed_x,
            "eta_seconds": self.eta_seconds,
            "logs": list(self.logs),
            "live_segments": list(self.live_segments[-50:]),
            "slug": self.slug,
            "error": self.error,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        event = {"type": event_type, **payload}
        for loop, queue in list(self.subscribers):
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, event)


def _safe_transcript_dir(base_dir: Path, slug: str) -> Path | None:
    if not slug or not _SAFE_SLUG_RE.match(slug):
        return None
    resolved_base = base_dir.resolve()
    target = (resolved_base / slug).resolve()
    if resolved_base not in target.parents:
        return None
    return target


def _list_saved_transcripts(transcripts_dir: Path) -> list[dict[str, Any]]:
    if not transcripts_dir.exists():
        return []

    items: list[dict[str, Any]] = []
    for entry in sorted(transcripts_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not entry.is_dir():
            continue
        json_path = entry / "transcript.json"
        md_path = entry / "transcript.md"
        txt_path = entry / "transcript.txt"
        if not (json_path.exists() or md_path.exists()):
            continue

        formats = [
            fmt
            for fmt in ("md", "txt", "srt", "json")
            if (entry / f"transcript.{fmt}").exists()
        ]
        mtime = entry.stat().st_mtime

        if json_path.exists():
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
                meta = data.get("metadata") or {}
                segments = data.get("segments") or []
                full_text = " ".join(s.get("text", "") for s in segments)
                dur = meta.get("duration_seconds")
                if dur is None and segments:
                    dur = segments[-1].get("end")
                items.append(
                    {
                        "slug": entry.name,
                        "title": meta.get("title") or entry.name,
                        "channel": meta.get("channel"),
                        "source": meta.get("webpage_url") or meta.get("source"),
                        "upload_date": meta.get("upload_date"),
                        "duration_seconds": dur,
                        "duration_formatted": format_timestamp(dur) if dur is not None else None,
                        "method": data.get("method"),
                        "model": data.get("model"),
                        "language": data.get("language"),
                        "segment_count": data.get("segment_count", len(segments)),
                        "word_count": len(full_text.split()),
                        "formats": formats,
                        "updated_at": mtime,
                    }
                )
                continue
            except Exception:
                pass

        text = (txt_path if txt_path.exists() else md_path).read_text(encoding="utf-8")
        items.append(
            {
                "slug": entry.name,
                "title": entry.name,
                "channel": None,
                "source": None,
                "upload_date": None,
                "duration_seconds": None,
                "duration_formatted": None,
                "method": None,
                "model": None,
                "language": None,
                "segment_count": 0,
                "word_count": len(text.split()),
                "formats": formats,
                "updated_at": mtime,
            }
        )

    return items


def _read_saved_transcript(transcripts_dir: Path, slug: str) -> dict[str, Any] | None:
    target = _safe_transcript_dir(transcripts_dir, slug)
    if target is None or not target.is_dir():
        return None

    json_path = target / "transcript.json"
    md_path = target / "transcript.md"
    txt_path = target / "transcript.txt"
    srt_path = target / "transcript.srt"

    if not any(p.exists() for p in (json_path, md_path, txt_path, srt_path)):
        return None

    data: dict[str, Any] = {}
    if json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))

    meta = data.get("metadata") or {"title": slug}
    segments = data.get("segments") or []
    dur = meta.get("duration_seconds")
    if dur is None and segments:
        dur = segments[-1].get("end")
    meta["duration_seconds"] = dur
    meta["duration_formatted"] = format_timestamp(dur) if dur is not None else None

    md_content = md_path.read_text(encoding="utf-8") if md_path.exists() else ""
    txt_content = txt_path.read_text(encoding="utf-8") if txt_path.exists() else ""
    srt_content = srt_path.read_text(encoding="utf-8") if srt_path.exists() else ""
    json_content = json_path.read_text(encoding="utf-8") if json_path.exists() else "{}"

    word_count = len((txt_content or " ".join(s.get("text", "") for s in segments)).split())
    return {
        "slug": slug,
        "metadata": meta,
        "method": data.get("method"),
        "model": data.get("model"),
        "language": data.get("language"),
        "segment_count": data.get("segment_count", len(segments)),
        "word_count": word_count,
        "segments": segments,
        "formats": {
            "md": md_content,
            "txt": txt_content,
            "srt": srt_content,
            "json": json_content,
        },
        "available_formats": [
            fmt
            for fmt in ("md", "txt", "srt", "json")
            if (target / f"transcript.{fmt}").exists()
        ],
    }


def _infer_stage_and_progress(message: str, current_progress: int) -> tuple[str | None, int]:
    lower = message.lower()
    if "inspecting source" in lower:
        return "Inspecting source", max(current_progress, 6)
    if "checking youtube captions" in lower or "checking site subtitles" in lower:
        return "Checking captions", max(current_progress, 14)
    if "fetched" in lower and ("caption" in lower or "subtitle" in lower):
        return "Formatting transcript", max(current_progress, 88)
    if "downloading/extracting audio" in lower:
        return "Downloading audio", max(current_progress, 18)
    if "audio ready" in lower:
        return "Audio ready", max(current_progress, 28)
    if "using cached faster-whisper" in lower:
        return "Model cached (ready)", max(current_progress, 34)
    if "loading faster-whisper" in lower:
        return "Loading Whisper model", max(current_progress, 32)
    if "transcribing audio" in lower:
        return "Transcribing", max(current_progress, 36)
    match = _PROGRESS_RE.search(message)
    if match:
        pct = int(match.group(1))
        mapped = 36 + int(pct * 0.60)
        return f"Transcribing ({pct}%)", max(current_progress, min(mapped, 96))
    if "whisper transcription complete" in lower:
        return "Saving files", max(current_progress, 97)
    return None, current_progress


def create_app(transcripts_dir: Path | None = None) -> Starlette:
    base_dir = (transcripts_dir or (Path.cwd() / "transcripts")).expanduser().resolve()
    jobs: dict[str, JobState] = {}
    jobs_lock = threading.Lock()
    best_device, best_compute = detect_best_device()

    async def index(_request: Request) -> Response:
        html_path = _STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "transcripts_dir": str(base_dir),
                "device": best_device,
                "compute_type": best_compute,
            }
        )

    async def capabilities(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "device": best_device,
                "compute_type": best_compute,
                "cpu_count": os.cpu_count() or 4,
                "recommended_model": "turbo",
                "models": ["tiny", "base", "small", "turbo", "distil-large-v3", "medium", "large-v3"],
            }
        )

    async def list_transcripts(_request: Request) -> JSONResponse:
        return JSONResponse({"items": _list_saved_transcripts(base_dir)})

    async def get_transcript(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        item = _read_saved_transcript(base_dir, slug)
        if item is None:
            return JSONResponse({"error": "Transcript not found"}, status_code=404)
        return JSONResponse(item)

    async def download_transcript(request: Request) -> Response:
        slug = request.path_params["slug"]
        fmt = request.path_params["fmt"].lower()
        if fmt not in {"md", "txt", "srt", "json"}:
            return JSONResponse({"error": "Unsupported format"}, status_code=400)
        target = _safe_transcript_dir(base_dir, slug)
        if target is None:
            return JSONResponse({"error": "Invalid transcript slug"}, status_code=400)
        file_path = target / f"transcript.{fmt}"
        if not file_path.exists():
            return JSONResponse({"error": "File not found"}, status_code=404)
        return FileResponse(
            file_path,
            filename=f"{slug}.{fmt}",
            media_type="application/octet-stream",
        )

    async def delete_transcript(request: Request) -> JSONResponse:
        slug = request.path_params["slug"]
        target = _safe_transcript_dir(base_dir, slug)
        if target is None or not target.is_dir():
            return JSONResponse({"error": "Transcript not found"}, status_code=404)
        shutil.rmtree(target)
        return JSONResponse({"deleted": slug})

    async def inspect_source(request: Request) -> JSONResponse:
        body = await request.json()
        source = (body.get("source") or "").strip()
        if not source:
            return JSONResponse({"error": "Source URL or file path is required."}, status_code=400)
        try:
            meta = await asyncio.to_thread(get_video_metadata, source)
            data = meta.to_dict()
            data["duration_formatted"] = (
                format_timestamp(meta.duration_seconds)
                if meta.duration_seconds is not None
                else None
            )
            return JSONResponse(data)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    def _run_job(
        job: JobState,
        source: str,
        *,
        mode: str,
        model_size: str,
        language: str | None,
        allow_auto_captions: bool,
        device: str,
        batch_size: int,
        cleanup_dir: Path | None = None,
        override_title: str | None = None,
    ) -> None:
        job.status = "running"
        job.stage = "Starting"
        job.progress = 4
        job.publish("state", job.snapshot())

        def on_log(msg: str) -> None:
            job.logs.append(msg)
            stage, progress = _infer_stage_and_progress(msg, job.progress)
            if stage:
                job.stage = stage
            job.progress = progress
            job.publish(
                "log",
                {
                    "message": msg,
                    "stage": job.stage,
                    "progress": job.progress,
                    "speed_x": job.speed_x,
                    "eta_seconds": job.eta_seconds,
                },
            )

        def on_progress(info: dict[str, Any]) -> None:
            pct = int(info.get("percent", 0))
            job.progress = max(job.progress, min(96, 36 + int(pct * 0.60)))
            job.speed_x = info.get("speed_x")
            job.eta_seconds = info.get("eta_seconds")
            job.stage = f"Transcribing ({pct}%)"
            job.publish(
                "progress",
                {
                    "stage": job.stage,
                    "progress": job.progress,
                    "whisper_percent": pct,
                    "speed_x": job.speed_x,
                    "eta_seconds": job.eta_seconds,
                    "segment_count": info.get("segment_count"),
                },
            )

        def on_segment(seg: TranscriptSegment) -> None:
            item = {
                "start": round(seg.start, 2),
                "ts": format_timestamp(seg.start),
                "text": seg.text,
            }
            job.live_segments.append(item)
            job.publish("segment", {"segment": item})

        try:
            result = transcribe_video(
                source,
                mode=mode,
                model_size=model_size,
                language=language or None,
                allow_auto_captions=allow_auto_captions,
                device=device,
                batch_size=batch_size,
                log=on_log,
                on_progress=on_progress,
                on_segment=on_segment,
                cancel_event=job.cancel_event,
            )
            if override_title:
                result.metadata.title = override_title

            slug = slugify(result.metadata.title)
            vid = result.metadata.video_id
            vid_suffix = f"-{vid}" if vid and slugify(vid) != slug else ""
            folder_name = f"{slug}{vid_suffix}"
            out_dir = base_dir / folder_name
            write_outputs(result, out_dir, ["md", "txt", "srt", "json"])

            job.slug = folder_name
            job.status = "completed"
            job.stage = "Completed"
            job.progress = 100
            job.eta_seconds = 0
            job.finished_at = time.time()
            job.logs.append(f"Saved transcript to {out_dir}")
            job.publish(
                "complete",
                {
                    **job.snapshot(),
                    "transcript": {
                        "slug": folder_name,
                        "metadata": {
                            **result.metadata.to_dict(),
                            "duration_formatted": (
                                format_timestamp(result.metadata.duration_seconds)
                                if result.metadata.duration_seconds is not None
                                else None
                            ),
                        },
                        "method": result.method,
                        "model": result.model,
                        "language": result.language,
                        "segment_count": len(result.segments),
                        "word_count": len(result.full_text.split()),
                        "segments": [s.to_dict() for s in result.segments],
                        "formats": {
                            "md": render_markdown(result),
                            "txt": render_text(result),
                            "srt": render_srt(result),
                            "json": render_json(result),
                        },
                        "available_formats": ["md", "txt", "srt", "json"],
                    },
                },
            )
        except TranscriptionCancelled:
            job.status = "cancelled"
            job.stage = "Cancelled"
            job.finished_at = time.time()
            job.logs.append("Transcription cancelled by user.")
            job.publish("cancelled", job.snapshot())
        except Exception as exc:
            job.status = "error"
            job.stage = "Failed"
            job.error = str(exc)
            job.finished_at = time.time()
            job.logs.append(f"Error: {exc}")
            job.publish("error", job.snapshot())
        finally:
            if cleanup_dir and cleanup_dir.exists():
                shutil.rmtree(cleanup_dir, ignore_errors=True)

    async def create_job(request: Request) -> JSONResponse:
        content_type = request.headers.get("content-type", "")
        cleanup_dir: Path | None = None
        override_title: str | None = None

        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                return JSONResponse({"error": "No media file uploaded."}, status_code=400)

            filename = getattr(upload, "filename", None) or "upload.mp4"
            cleanup_dir = Path(tempfile.mkdtemp(prefix="vt-upload-"))
            safe_name = Path(filename).name
            dest = cleanup_dir / safe_name
            data = await upload.read()
            if not data:
                shutil.rmtree(cleanup_dir, ignore_errors=True)
                return JSONResponse({"error": "Uploaded file is empty."}, status_code=400)
            dest.write_bytes(data)

            source = str(dest)
            source_label = safe_name
            override_title = Path(safe_name).stem
            mode = str(form.get("mode") or "whisper")
            if mode == "captions":
                mode = "whisper"
            model_size = str(form.get("model") or "turbo")
            language = str(form.get("language") or "").strip() or None
            allow_auto_captions = str(form.get("allow_auto_captions", "true")).lower() != "false"
            device = str(form.get("device") or "auto")
            batch_size = int(form.get("batch_size") or 8)
        else:
            body = await request.json()
            source = str(body.get("source") or "").strip()
            if not source:
                return JSONResponse(
                    {"error": "Please enter a video URL or local file path."},
                    status_code=400,
                )
            source_label = source
            mode = str(body.get("mode") or "auto")
            model_size = str(body.get("model") or "turbo")
            language = str(body.get("language") or "").strip() or None
            allow_auto_captions = bool(body.get("allow_auto_captions", True))
            device = str(body.get("device") or "auto")
            batch_size = int(body.get("batch_size") or 8)

        if mode not in {"auto", "captions", "whisper"}:
            if cleanup_dir:
                shutil.rmtree(cleanup_dir, ignore_errors=True)
            return JSONResponse({"error": f"Invalid mode: {mode}"}, status_code=400)

        job_id = uuid.uuid4().hex[:12]
        job = JobState(id=job_id, source_label=source_label, mode=mode, model=model_size)
        with jobs_lock:
            jobs[job_id] = job

        worker = threading.Thread(
            target=_run_job,
            args=(job, source),
            kwargs={
                "mode": mode,
                "model_size": model_size,
                "language": language,
                "allow_auto_captions": allow_auto_captions,
                "device": device,
                "batch_size": max(1, min(batch_size, 32)),
                "cleanup_dir": cleanup_dir,
                "override_title": override_title,
            },
            daemon=True,
        )
        worker.start()
        return JSONResponse({"job_id": job_id, "job": job.snapshot()}, status_code=202)

    async def get_job(request: Request) -> JSONResponse:
        job_id = request.path_params["job_id"]
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            return JSONResponse({"error": "Job not found"}, status_code=404)
        return JSONResponse(job.snapshot())

    async def cancel_job(request: Request) -> JSONResponse:
        job_id = request.path_params["job_id"]
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            return JSONResponse({"error": "Job not found"}, status_code=404)
        if job.status in {"completed", "cancelled", "error"}:
            return JSONResponse(job.snapshot())
        job.cancel_event.set()
        job.stage = "Cancelling…"
        job.logs.append("Cancellation requested...")
        job.publish("log", {"message": "Cancellation requested...", "stage": job.stage, "progress": job.progress})
        return JSONResponse(job.snapshot())

    async def job_events(request: Request) -> Response:
        job_id = request.path_params["job_id"]
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            return JSONResponse({"error": "Job not found"}, status_code=404)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        job.subscribers.append((loop, queue))

        async def event_stream():
            try:
                yield f"data: {json.dumps({'type': 'state', **job.snapshot()})}\n\n"
                if job.status in {"completed", "cancelled", "error"}:
                    if job.status == "completed" and job.slug:
                        item = _read_saved_transcript(base_dir, job.slug)
                        yield f"data: {json.dumps({'type': 'complete', **job.snapshot(), 'transcript': item})}\n\n"
                    return

                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(event)}\n\n"
                        if event.get("type") in {"complete", "cancelled", "error"}:
                            break
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                try:
                    job.subscribers.remove((loop, queue))
                except ValueError:
                    pass

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    routes = [
        Route("/", index, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/capabilities", capabilities, methods=["GET"]),
        Route("/api/transcripts", list_transcripts, methods=["GET"]),
        Route("/api/transcripts/{slug}", get_transcript, methods=["GET"]),
        Route("/api/transcripts/{slug}", delete_transcript, methods=["DELETE"]),
        Route("/api/transcripts/{slug}/download/{fmt}", download_transcript, methods=["GET"]),
        Route("/api/inspect", inspect_source, methods=["POST"]),
        Route("/api/jobs", create_job, methods=["POST"]),
        Route("/api/jobs/{job_id}", get_job, methods=["GET"]),
        Route("/api/jobs/{job_id}/cancel", cancel_job, methods=["POST"]),
        Route("/api/jobs/{job_id}/events", job_events, methods=["GET"]),
    ]
    return Starlette(routes=routes)


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(
        prog="video-transcriber-ui",
        description="Launch the local Video Transcriber web GUI.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to. Default: 127.0.0.1.")
    parser.add_argument("--port", type=int, default=8420, help="Port to listen on. Default: 8420.")
    parser.add_argument(
        "--transcripts-dir",
        type=Path,
        default=None,
        help="Directory where transcripts are stored. Defaults to ./transcripts.",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the UI in your default browser.",
    )
    args = parser.parse_args(argv)

    url = f"http://{args.host}:{args.port}"
    print(f"Video Transcriber UI running at {url}", flush=True)
    if args.open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    app = create_app(transcripts_dir=args.transcripts_dir)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
