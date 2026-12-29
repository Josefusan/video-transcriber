from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from .models import TranscriptResult, TranscriptSegment, VideoMetadata

LogFn = Callable[[str], None]

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".heic", ".heif", ".tif", ".tiff", ".bmp", ".gif"}
)

_VISION_SWIFT_SOURCE = r"""
import Foundation
import Vision
import ImageIO

let args = CommandLine.arguments
guard args.count >= 2 else {
    fputs("Usage: vision-ocr <image_path> [lang]\n", stderr)
    exit(2)
}

let imagePath = args[1]
let langArg = args.count >= 3 ? args[2] : ""
let url = URL(fileURLWithPath: imagePath)

guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
      let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
    fputs("Failed to load image: \(imagePath)\n", stderr)
    exit(1)
}

var observationsOut: [[String: Any]] = []
var requestError: Error? = nil

let request = VNRecognizeTextRequest { req, err in
    if let err = err {
        requestError = err
        return
    }
    guard let results = req.results as? [VNRecognizedTextObservation] else { return }
    for obs in results {
        guard let top = obs.topCandidates(1).first else { continue }
        let box = obs.boundingBox
        // Convert Vision bottom-left origin to top-left normalized coordinates
        observationsOut.append([
            "text": top.string,
            "confidence": Double(top.confidence),
            "x": Double(box.origin.x),
            "y": Double(1.0 - box.origin.y - box.size.height),
            "w": Double(box.size.width),
            "h": Double(box.size.height),
        ])
    }
}

request.recognitionLevel = .accurate
request.usesLanguageCorrection = true
if !langArg.isEmpty {
    request.recognitionLanguages = [langArg]
} else {
    request.automaticallyDetectsLanguage = true
}

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
} catch {
    fputs("Vision OCR error: \(error)\n", stderr)
    exit(1)
}

if let err = requestError {
    fputs("Vision OCR error: \(err)\n", stderr)
    exit(1)
}

let payload: [String: Any] = [
    "width": cgImage.width,
    "height": cgImage.height,
    "observations": observationsOut,
]

let jsonData = try JSONSerialization.data(withJSONObject: payload, options: [])
FileHandle.standardOutput.write(jsonData)
"""


def _vision_binary_path() -> Path:
    digest = hashlib.sha256(_VISION_SWIFT_SOURCE.encode("utf-8")).hexdigest()[:12]
    cache_dir = Path.home() / ".cache" / "video-transcriber"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"vision-ocr-{digest}"


def _ensure_vision_binary(log: LogFn | None = None) -> Path | None:
    if sys.platform != "darwin":
        return None
    swiftc = shutil.which("swiftc")
    if not swiftc:
        return None

    binary = _vision_binary_path()
    if binary.exists() and os.access(binary, os.X_OK):
        return binary

    if log:
        log("Compiling native macOS Apple Vision OCR helper (one-time)...")

    tmp_dir = Path(tempfile.mkdtemp(prefix="vt-vision-"))
    try:
        src = tmp_dir / "vision_ocr.swift"
        src.write_text(_VISION_SWIFT_SOURCE, encoding="utf-8")
        tmp_bin = tmp_dir / "vision-ocr"
        subprocess.run(
            [swiftc, "-O", str(src), "-o", str(tmp_bin)],
            capture_output=True,
            text=True,
            check=True,
        )
        shutil.move(str(tmp_bin), str(binary))
        binary.chmod(0o755)
        return binary
    except Exception:
        return None
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _ocr_apple_vision(
    image_path: Path,
    *,
    language: str | None = None,
    log: LogFn | None = None,
) -> list[dict[str, Any]]:
    binary = _ensure_vision_binary(log=log)
    if binary is None:
        raise RuntimeError("Apple Vision OCR helper is unavailable.")

    cmd = [str(binary), str(image_path)]
    if language:
        cmd.append(language)

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout or "{}")
    return list(payload.get("observations") or [])


def _ocr_tesseract(
    image_path: Path,
    *,
    language: str | None = None,
) -> list[dict[str, Any]]:
    tess = shutil.which("tesseract")
    if not tess:
        raise RuntimeError("Neither Apple Vision nor Tesseract OCR is available on this machine.")

    cmd = [tess, str(image_path), "stdout", "--psm", "3", "tsv"]
    if language:
        lang_map = {"en": "eng", "es": "spa", "fr": "fra", "de": "deu", "ja": "jpn", "zh": "chi_sim"}
        cmd.extend(["-l", lang_map.get(language.lower(), language)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines = proc.stdout.splitlines()
    if len(lines) <= 1:
        return []

    # Group words by (page, block, par, line)
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    max_x = 1.0
    max_y = 1.0
    for row in lines[1:]:
        cols = row.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text:
            continue
        left, top, width, height = float(cols[6]), float(cols[7]), float(cols[8]), float(cols[9])
        conf = float(cols[10]) if cols[10] not in {"", "-1"} else 50.0
        max_x = max(max_x, left + width)
        max_y = max(max_y, top + height)
        key = (cols[1], cols[2], cols[3], cols[4])
        grouped.setdefault(key, []).append(
            {"text": text, "x": left, "y": top, "w": width, "h": height, "conf": conf / 100.0}
        )

    observations: list[dict[str, Any]] = []
    for words in grouped.values():
        words.sort(key=lambda w: w["x"])
        x0 = min(w["x"] for w in words) / max_x
        y0 = min(w["y"] for w in words) / max_y
        x1 = max(w["x"] + w["w"] for w in words) / max_x
        y1 = max(w["y"] + w["h"] for w in words) / max_y
        avg_conf = sum(w["conf"] for w in words) / len(words)
        observations.append(
            {
                "text": " ".join(w["text"] for w in words),
                "confidence": avg_conf,
                "x": x0,
                "y": y0,
                "w": max(0.001, x1 - x0),
                "h": max(0.001, y1 - y0),
            }
        )
    return observations


def _reconstruct_layout_blocks(observations: list[dict[str, Any]]) -> list[str]:
    """Reconstruct natural reading-order lines and paragraphs from OCR bounding boxes."""
    cleaned = [
        obs
        for obs in observations
        if str(obs.get("text", "")).strip() and float(obs.get("confidence", 1.0)) >= 0.15
    ]
    if not cleaned:
        return []

    heights = [max(0.005, float(o.get("h", 0.02))) for o in cleaned]
    median_h = statistics.median(heights) if heights else 0.02

    # Sort roughly top-to-bottom, then left-to-right
    cleaned.sort(key=lambda o: (float(o["y"]), float(o["x"])))

    # Merge observations that share the same visual baseline into a single line
    merged_lines: list[dict[str, Any]] = []
    for obs in cleaned:
        y_mid = float(obs["y"]) + float(obs["h"]) * 0.5
        placed = False
        for line in reversed(merged_lines[-6:]):
            line_mid = line["y"] + line["h"] * 0.5
            tol = max(line["h"], float(obs["h"])) * 0.58
            if abs(y_mid - line_mid) <= tol:
                line["items"].append(obs)
                line["y"] = min(line["y"], float(obs["y"]))
                line["bottom"] = max(line["bottom"], float(obs["y"]) + float(obs["h"]))
                line["h"] = line["bottom"] - line["y"]
                placed = True
                break
        if not placed:
            merged_lines.append(
                {
                    "y": float(obs["y"]),
                    "bottom": float(obs["y"]) + float(obs["h"]),
                    "h": float(obs["h"]),
                    "items": [obs],
                }
            )

    merged_lines.sort(key=lambda ln: ln["y"])

    line_records: list[dict[str, Any]] = []
    for ln in merged_lines:
        items = sorted(ln["items"], key=lambda o: float(o["x"]))
        parts: list[str] = []
        for idx, item in enumerate(items):
            txt = re.sub(r"\s+", " ", str(item["text"])).strip()
            if not txt:
                continue
            if idx > 0:
                prev = items[idx - 1]
                gap_x = float(item["x"]) - (float(prev["x"]) + float(prev["w"]))
                sep = " — " if gap_x > 0.12 else " "
                parts.append(sep + txt)
            else:
                parts.append(txt)
        full_line = "".join(parts).strip()
        if full_line:
            line_records.append(
                {
                    "text": full_line,
                    "y": ln["y"],
                    "bottom": ln["bottom"],
                    "h": ln["h"],
                    "x": float(items[0]["x"]),
                }
            )

    if not line_records:
        return []

    # Group visual lines into logical paragraphs/sections based on vertical gaps, headings & bullets
    bullet_re = re.compile(r"^(?:[-•*▪◦●‣]|\d+[.)]|[A-Z][.)])\s+")
    blocks: list[str] = []
    cur_lines: list[str] = [line_records[0]["text"]]
    prev = line_records[0]

    for ln in line_records[1:]:
        v_gap = ln["y"] - prev["bottom"]
        is_heading = ln["h"] >= median_h * 1.32 and len(ln["text"]) <= 90
        prev_was_heading = prev["h"] >= median_h * 1.32 and len(prev["text"]) <= 90
        is_bullet = bool(bullet_re.match(ln["text"]))
        big_gap = v_gap > max(median_h * 1.15, 0.018)

        if big_gap or is_heading or prev_was_heading or is_bullet:
            blocks.append(" ".join(cur_lines).strip())
            cur_lines = [ln["text"]]
        else:
            cur_lines.append(ln["text"])
        prev = ln

    if cur_lines:
        blocks.append(" ".join(cur_lines).strip())

    return [b for b in blocks if b]


def _download_image_url(url: str, work_dir: Path) -> tuple[Path, str]:
    resp = requests.get(
        url,
        timeout=30,
        headers={"User-Agent": "video-transcriber/0.1 (+https://github.com/Josefusan/video-transcriber)"},
    )
    resp.raise_for_status()

    parsed = urlparse(url)
    url_name = Path(parsed.path).name
    ext = Path(url_name).suffix.lower()
    if ext not in IMAGE_EXTENSIONS:
        ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
        ext_map = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/webp": ".webp",
            "image/gif": ".gif",
            "image/heic": ".heic",
            "image/tiff": ".tiff",
            "image/bmp": ".bmp",
        }
        ext = ext_map.get(ctype, ".png")

    dest = work_dir / f"image{ext}"
    dest.write_bytes(resp.content)
    title = Path(url_name).stem if url_name and Path(url_name).stem else "image"
    return dest, title


def detect_ocr_engine() -> str:
    if sys.platform == "darwin" and shutil.which("swiftc"):
        return "apple-vision-ocr"
    if shutil.which("tesseract"):
        return "tesseract-ocr"
    return "unavailable"


def extract_text_from_images(
    sources: list[str],
    *,
    language: str | None = None,
    title: str | None = None,
    keep_image_dir: Path | None = None,
    log: LogFn | None = None,
) -> TranscriptResult:
    """Extract layout-ordered text from any number of local image files or image URLs (in parallel)."""
    if not sources:
        raise ValueError("At least one image source is required.")

    logger = log or (lambda msg: print(msg, file=sys.stderr))
    temp_dir = Path(tempfile.mkdtemp(prefix="vt-ocr-"))
    total = len(sources)
    first_title = title
    primary_source = sources[0]
    first_is_url = primary_source.startswith(("http://", "https://"))

    try:
        # Ensure Apple Vision helper is compiled once before fanning out across threads
        _ensure_vision_binary(log=logger)

        resolved_items: list[tuple[int, Path, str]] = []
        gallery_dir: Path | None = None
        if keep_image_dir is not None:
            keep_image_dir.mkdir(parents=True, exist_ok=True)
            gallery_dir = keep_image_dir / "images"
            gallery_dir.mkdir(parents=True, exist_ok=True)

        for idx, src in enumerate(sources):
            is_remote = src.startswith(("http://", "https://"))
            if is_remote:
                logger(f"Downloading image ({idx + 1}/{total}): {src}")
                img_sub = temp_dir / f"dl-{idx:04d}"
                img_sub.mkdir(parents=True, exist_ok=True)
                img_path, inferred_title = _download_image_url(src, img_sub)
                if not first_title:
                    first_title = inferred_title
                display_stem = inferred_title
            else:
                img_path = Path(src).expanduser().resolve()
                if not img_path.exists():
                    raise FileNotFoundError(f"Image file not found: {img_path}")
                if not first_title:
                    first_title = img_path.stem
                display_stem = img_path.stem

            if keep_image_dir is not None and gallery_dir is not None:
                ext = img_path.suffix.lower() or ".png"
                safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", display_stem).strip("-") or f"img-{idx + 1}"
                gallery_name = f"{idx + 1:03d}-{safe_stem[:48]}{ext}"
                shutil.copy2(img_path, gallery_dir / gallery_name)
                if idx == 0:
                    shutil.copy2(img_path, keep_image_dir / f"image{ext}")

            resolved_items.append((idx, img_path, display_stem))

        def _ocr_one(item: tuple[int, Path, str]) -> tuple[int, str, list[str], str]:
            idx_i, path_i, stem_i = item
            try:
                observations = _ocr_apple_vision(path_i, language=language)
                method = "apple-vision-ocr"
            except Exception as exc:
                if idx_i == 0:
                    logger(f"Apple Vision OCR unavailable ({exc}); trying Tesseract OCR...")
                observations = _ocr_tesseract(path_i, language=language)
                method = "tesseract-ocr"
            blocks_i = _reconstruct_layout_blocks(observations)
            logger(f"OCR {idx_i + 1}/{total} ({path_i.name}): {len(blocks_i)} block(s) via {method}.")
            return idx_i, stem_i, blocks_i, method

        max_workers = min(max(1, os.cpu_count() or 4), 4, total)
        if total > 1:
            logger(f"Running local OCR across {total} images ({max_workers} parallel workers)...")
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                ocr_results = list(pool.map(_ocr_one, resolved_items))
        else:
            ocr_results = [_ocr_one(resolved_items[0])]

        ocr_results.sort(key=lambda r: r[0])

        all_segments: list[TranscriptSegment] = []
        method_used = ocr_results[0][3] if ocr_results else "apple-vision-ocr"
        cursor = 0.0
        for idx_i, stem_i, blocks_i, _method_i in ocr_results:
            if total > 1 and blocks_i:
                all_segments.append(
                    TranscriptSegment(
                        start=cursor,
                        end=cursor + 1.0,
                        text=f"Image {idx_i + 1}: {stem_i}",
                    )
                )
                cursor += 4.0

            for block in blocks_i:
                dur = max(2.0, min(12.0, len(block.split()) * 0.35))
                all_segments.append(
                    TranscriptSegment(start=cursor, end=cursor + dur, text=block)
                )
                cursor += dur + 3.0

        final_title = first_title or "Image Extraction"
        if not title:
            from .skills import _is_generic_filename, extract_skills

            if _is_generic_filename(final_title) and all_segments:
                temp_meta = VideoMetadata(
                    source=primary_source,
                    title=final_title,
                    is_url=first_is_url,
                    channel=f"{total} image{'s' if total != 1 else ''}",
                    duration_seconds=None,
                    extractor="image-ocr",
                    webpage_url=primary_source if first_is_url else None,
                )
                inferred = extract_skills(
                    TranscriptResult(
                        metadata=temp_meta,
                        segments=all_segments,
                        method=method_used,
                        language=language or "auto",
                    ),
                    max_skills=0,
                )
                if inferred.source_title and not _is_generic_filename(inferred.source_title):
                    final_title = inferred.source_title
            elif total > 1:
                final_title = f"{final_title} (+{total - 1} more)"

        meta = VideoMetadata(
            source=primary_source,
            title=final_title,
            is_url=first_is_url,
            channel=f"{total} image{'s' if total != 1 else ''}",
            duration_seconds=None,
            extractor="image-ocr",
            webpage_url=primary_source if first_is_url else None,
        )
        return TranscriptResult(
            metadata=meta,
            segments=all_segments,
            method=method_used,
            language=language or "auto",
            model=None,
        )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def extract_text_from_image(
    source: str,
    *,
    language: str | None = None,
    title: str | None = None,
    keep_image_dir: Path | None = None,
    log: LogFn | None = None,
) -> TranscriptResult:
    return extract_text_from_images(
        [source],
        language=language,
        title=title,
        keep_image_dir=keep_image_dir,
        log=log,
    )
