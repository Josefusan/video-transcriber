from __future__ import annotations

import io
import json
import math
import re
import shutil
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .formatters import format_timestamp, group_segments_into_paragraphs
from .models import TranscriptResult, TranscriptSegment, VideoMetadata
from .sources import slugify

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "above", "actually", "after", "again", "against", "all", "almost",
        "also", "always", "am", "an", "and", "another", "any", "are", "aren", "around",
        "as", "at", "back", "basically", "be", "because", "been", "before", "being",
        "below", "between", "big", "bit", "both", "bunch", "but", "by", "can", "cannot",
        "cant", "come", "comes", "cool", "could", "couple", "day", "days", "did", "didn",
        "different", "do", "does", "doesn", "doing", "don", "done", "down", "during",
        "each", "either", "else", "end", "enough", "essentially", "etc", "even", "ever",
        "every", "everybody", "everyone", "everything", "example", "few", "find", "first",
        "for", "from", "get", "gets", "getting", "give", "gives", "go", "goes", "going",
        "gonna", "good", "got", "great", "guess", "guy", "guys", "had", "has", "have",
        "having", "he", "her", "here", "hey", "him", "his", "how", "i", "if", "im", "in",
        "into", "is", "isn", "it", "its", "just", "keep", "kind", "know", "last", "let",
        "lets", "like", "little", "ll", "look", "lot", "make", "makes", "making", "many",
        "may", "maybe", "me", "mean", "means", "might", "more", "most", "much", "my",
        "need", "never", "new", "next", "no", "not", "now", "number", "obviously", "of",
        "off", "often", "oh", "ok", "okay", "on", "once", "one", "only", "or", "other",
        "our", "out", "over", "own", "part", "people", "person", "point", "pretty",
        "probably", "put", "quite", "re", "really", "right", "said", "same", "say",
        "saying", "says", "see", "she", "should", "show", "simple", "simply", "since",
        "so", "some", "somebody", "someone", "something", "sometimes", "sort", "start",
        "still", "stuff", "such", "super", "sure", "take", "talk", "talking", "tell",
        "than", "thank", "thanks", "that", "thats", "the", "their", "them", "then",
        "there", "these", "they", "thing", "things", "think", "this", "those", "though",
        "through", "time", "times", "to", "today", "too", "try", "trying", "two", "uh",
        "um", "under", "up", "us", "use", "used", "using", "ve", "very", "video", "want",
        "was", "way", "we", "well", "went", "were", "what", "whatever", "whatnot", "when",
        "where", "which", "while", "who", "whole", "why", "will", "with", "within",
        "without", "won", "work", "working", "works", "would", "yeah", "yes", "yet", "yo",
        "you", "your", "youre",
    }
)

# Explicit spoken topic transition cues (checked near the start of a paragraph)
_EXPLICIT_TRANSITION_RE = re.compile(
    r"(?i)(?:^|[.!?]\s+)(?:"
    r"(?:okay|ok|all right|alright|cool|so|now|next|then)[,\s]+){0,2}"
    r"(?:"
    r"let'?s\s+(?:talk\s+about|look\s+at|go\s+(?:to|over|through)|jump\s+into|move\s+on\s+to|cover)\s+(?:the\s+)?(?P<topic_a>[A-Za-z0-9][A-Za-z0-9\s\-/]{2,55})"
    r"|(?:the\s+)?(?P<ord>first|second|third|fourth|fifth|sixth|seventh|eighth|next|final|last)\s+(?:thing|part|step|reason|leg|pillar|bucket|point|one|technique|stage|strategy|rule)(?:\s+(?:is|i\s+would\s+say|we(?:'ll|\s+will)\s+cover|has\s+to\s+do\s+with))?(?:[:,\s]+(?P<topic_b>[A-Za-z0-9][A-Za-z0-9\s\-/]{2,55}))?"
    r"|(?:step|part|bucket|pillar|offer\s+type|section|phase|number)\s+(?P<num>\d+|one|two|three|four|five|six|seven|eight)(?:[:,\s]+(?P<topic_c>[A-Za-z0-9][A-Za-z0-9\s\-/]{2,55}))?"
    r"|(?:now\s+)?(?:some\s+)?(?P<topic_d>rules\s+of\s+thumb|numbers\s+to\s+watch|in\s+summary|to\s+wrap\s+up|to\s+summarize|key\s+takeaways|health\s+checks|capacity\s+math|list\s+hygiene|warm[- ]?up|esp\s+matching|deliverability|public\s+signals|social\s+signals|gtm\s+moments|lead\s+sourcing\s+waterfall|reply\s+system)"
    r"|another\s+(?:technique|way\s+to|important\s+(?:thing|part)|type\s+of)\s+(?P<topic_e>[A-Za-z0-9][A-Za-z0-9\s\-/]{2,55})"
    r")"
)

_ACTION_SENTENCE_RE = re.compile(
    r"(?i)\b(?:"
    r"step\s+\d+|start\s+(?:by|with)|make\s+sure|you\s+(?:want|need|should|have)\s+to|"
    r"use\s+[A-Z0-9][A-Za-z0-9.\-]*|run\s+|set\s+up|create\s+|build\s+|verify\s+|"
    r"scrape\s+|warm\s+up|send\s+|route\s+|shard\s+|separate\s+|split\s+|check\s+|"
    r"test\s+|track\s+|switch\s+|swap\s+|replace\s+|configure\s+|install\s+"
    r")"
)

_RULE_SENTENCE_RE = re.compile(
    r"(?i)\b(?:"
    r"never|don'?t|do\s+not|avoid|always|only\s+(?:judge|use|buy|send|change)|"
    r"stop\s+(?:your|the)|drop\s+it|get\s+rid\s+of|under\s+\d|over\s+\d|at\s+least\s+\d|"
    r"below\s+\d|above\s+\d|must\s+|illegal|fined|warning|caveat|rule\s+of\s+thumb|"
    r"important\s+(?:thing|rule|to)|worst\s+thing"
    r")"
)

_METRIC_RE = re.compile(
    r"(?:"
    r"\$\d[\d,.]*(?:\s*(?:k|m|b|a\s+month|per\s+\w+|/mo|/month))?"
    r"|€\d[\d,.]*"
    r"|\b\d+(?:\.\d+)?%"
    r"|\b\d+\s*(?:out\s+of\s+\d+|/\d+)"
    r"|\b\d+(?:,\d{3})+\s+(?:sends|emails|leads|credits|people|companies|requests|tokens|words)"
    r"|\b\d+\s*(?:to|-)\s*\d+\s*(?:days|weeks|months|hours|minutes|seconds|inboxes|domains|people|emails)"
    r"|\b\d+x\b"
    r")",
    re.IGNORECASE,
)

_DOMAIN_RE = re.compile(
    r"\b(?:[a-z0-9](?:[a-z0-9-]{0,30}[a-z0-9])?\.(?:com|io|dev|ai|org|net|co|app|gg|sh)(?:/[A-Za-z0-9._-]+)?)\b",
    re.IGNORECASE,
)

_ACRONYM_OR_TECH_RE = re.compile(
    r"\b(?:[A-Z]{2,6}(?:-[A-Z0-9]{2,6})?|[a-z][A-Z][A-Za-z0-9\-]+|[A-Z][a-z]+[A-Z][A-Za-z0-9\-]*)\b"
)

_PROPER_PHRASE_RE = re.compile(
    r"(?<=[a-z,;:]\s)([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+){0,2})"
)

_TITLE_NOISE_WORDS: frozenset[str] = frozenset(
    {
        "across", "again", "ago", "allow", "allows", "alone", "already", "ask", "asked",
        "asks", "away", "becomes", "begin", "behind", "believe", "best", "better",
        "billion", "boom", "bring", "brings", "call", "called", "change", "check",
        "com", "comes", "couple", "eight", "else", "end", "everyone", "far", "fifth",
        "figure", "final", "fit", "five", "four", "fourth", "front", "full", "give",
        "gives", "happen", "happened", "happens", "hard", "help", "high", "holds",
        "hour", "hours", "hundred", "idea", "important", "inside", "interesting",
        "keep", "kept", "known", "large", "last", "leave", "left", "less", "long",
        "look", "looks", "lot", "main", "million", "minute", "minutes", "month",
        "months", "move", "music", "name", "next", "nine", "number", "old", "open",
        "order", "outside", "part", "past", "pay", "per", "place", "play", "point",
        "pretty", "put", "question", "questions", "quick", "real", "reason", "rest",
        "right", "run", "runs", "said", "second", "see", "seen", "send", "sends",
        "set", "seven", "share", "short", "show", "shows", "side", "single", "six",
        "small", "sound", "speak", "spend", "spent", "start", "started", "starts",
        "stay", "step", "steps", "stop", "story", "talk", "ten", "tenth", "third",
        "thousand", "three", "time", "times", "together", "top", "turn", "turns",
        "type", "use", "uses", "version", "watch", "week", "weeks", "wherever",
        "word", "words", "world", "wrong", "year", "years", "zero",
    }
)


@dataclass(slots=True)
class TopicSkill:
    slug: str
    title: str
    description: str
    start_seconds: float
    end_seconds: float
    start_formatted: str
    end_formatted: str
    word_count: int
    keywords: list[str] = field(default_factory=list)
    when_to_use: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    excerpts: list[dict[str, Any]] = field(default_factory=list)
    filename: str = "SKILL.md"
    markdown: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class SkillBundle:
    source_title: str
    source_url: str | None
    channel: str | None
    duration_formatted: str | None
    skill_count: int
    skills: list[TopicSkill] = field(default_factory=list)
    index_markdown: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_title": self.source_title,
            "source_url": self.source_url,
            "channel": self.channel,
            "duration_formatted": self.duration_formatted,
            "skill_count": self.skill_count,
            "index_markdown": self.index_markdown,
            "skills": [s.to_dict() for s in self.skills],
        }


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")


def _normalize_token(tok: str) -> str:
    t = tok.lower().strip("'-")
    if len(t) > 5 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 5 and t.endswith("ing"):
        return t[:-3]
    if len(t) > 4 and t.endswith("ed"):
        return t[:-2]
    if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def _tokenize_content(text: str) -> list[str]:
    raw = re.findall(r"[A-Za-z][A-Za-z0-9\-]{1,}|[\u4e00-\u9fff\u3040-\u30ff]+", text)
    out: list[str] = []
    for tok in raw:
        low = tok.lower()
        if low in _STOPWORDS or len(low) < 2:
            continue
        norm = _normalize_token(low)
        if norm and norm not in _STOPWORDS and len(norm) >= 2:
            out.append(norm)
    return out


def _clean_phrase_candidate(raw: str | None) -> str | None:
    if not raw:
        return None
    # Cut off at clause boundaries / filler tails
    cleaned = re.split(
        r"\b(?:because|which|that|so|and\s+then|when|where|if|okay|right|you\s+know|basically|essentially)\b|[.,?!]",
        raw,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -,:;\"'")
    words = cleaned.split()
    if not words:
        return None
    # Strip trailing weak words
    while words and words[-1].lower() in _STOPWORDS | {"the", "a", "an", "to", "of", "for", "in", "on", "with"}:
        words.pop()
    while words and words[0].lower() in {"the", "a", "an", "is", "are", "about", "of"}:
        words.pop(0)
    if not (1 <= len(words) <= 7):
        return None
    candidate = " ".join(words)
    if len(candidate) < 3:
        return None
    # Avoid generic non-topical phrases
    if all(w.lower() in _STOPWORDS for w in words):
        return None
    return candidate


_IMAGE_HEADING_RE = re.compile(
    r"^(?:Image\s+\d+:\s*(?P<img_title>.+)|(?:\d+[.)]\s+|#{1,3}\s+)(?P<num_title>[A-Za-z0-9][^\n]{2,80}))$"
)

_GENERIC_FILENAME_RE = re.compile(
    r"(?i)^(?:screenshot|screen[\s_-]*shot|img|image|dsc|pxl|photo|pic|picture|capture|paste|clip|upload|scan|file|doc|slide|page)[\s_\-0-9t:.]*$"
    r"|^(?:\d{4}[-_]\d{2}[-_]\d{2}[t_\- ]?\d{2}[-_:]?\d{2}[-_:]?\d{2}.*)$"
    r"|^[0-9a-f]{8,}$"
)

_IMAGE_MARKER_LINE_RE = re.compile(r"^Image\s+\d+:\s*(.+)$", re.IGNORECASE)
_SECTION_BANNER_RE = re.compile(
    r"(?i)\b(?:section|part|chapter|module|lesson|pillar|phase)\s*0*\d{1,2}\b"
)


def _is_generic_filename(text: str | None) -> bool:
    if not text:
        return True
    cleaned = re.sub(r"\(\+\d+\s+more\)$", "", text.strip(), flags=re.IGNORECASE).strip()
    if not cleaned:
        return True
    if _GENERIC_FILENAME_RE.match(cleaned):
        return True
    # Catch timestamped screenshot names like "screenshot-2026-12-29T01-54-49-1"
    if re.search(r"(?i)screenshot|20\d{2}[-_]\d{2}[-_]\d{2}[t_\-]\d{2}", cleaned):
        return True
    return False


def _detect_explicit_cue(paragraph_text: str) -> tuple[float, str | None]:
    """Check the opening 180 chars of a paragraph for a spoken or visual topic shift."""
    stripped = paragraph_text.strip()
    img_m = _IMAGE_HEADING_RE.match(stripped)
    if img_m:
        img_title = (img_m.group("img_title") or "").strip(" .:-")
        num_title = (img_m.group("num_title") or "").strip(" .:-")
        if img_title:
            # Always treat Image N markers as strong topic boundaries,
            # but ignore generic screenshot/camera filenames as titles!
            return 2.4, None if _is_generic_filename(img_title) else img_title
        if num_title:
            return 2.2, num_title

    head = stripped[:180]
    m = _EXPLICIT_TRANSITION_RE.search(head)
    if not m:
        return 0.0, None
    hint = (
        _clean_phrase_candidate(m.group("topic_a"))
        or _clean_phrase_candidate(m.group("topic_b"))
        or _clean_phrase_candidate(m.group("topic_c"))
        or _clean_phrase_candidate(m.group("topic_d"))
        or _clean_phrase_candidate(m.group("topic_e"))
    )
    score = 1.15 if m.start() < 45 else 0.75
    return score, hint


def _cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(v * vec_b.get(k, 0.0) for k, v in vec_a.items())
    if dot <= 0.0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    return dot / (norm_a * norm_b) if norm_a > 0 and norm_b > 0 else 0.0


def _build_tfidf_vectors(doc_tokens: list[list[str]]) -> tuple[list[dict[str, float]], dict[str, float]]:
    n_docs = max(1, len(doc_tokens))
    df: Counter[str] = Counter()
    for toks in doc_tokens:
        df.update(set(toks))
    idf = {term: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for term, freq in df.items()}

    vectors: list[dict[str, float]] = []
    for toks in doc_tokens:
        tf = Counter(toks)
        total = max(1, len(toks))
        vectors.append({t: (c / total) * idf[t] for t, c in tf.items()})
    return vectors, idf


def _segment_paragraphs_into_topics(
    paragraphs: list[tuple[float, float, str]],
    *,
    max_skills: int = 8,
    min_words_per_skill: int = 110,
    is_image_source: bool = False,
) -> list[tuple[list[tuple[float, float, str]], str | None]]:
    """Deterministically segment timestamped paragraphs into coherent topics.

    Combines spoken/visual discourse transition cues with TextTiling sliding-window
    TF-IDF lexical depth valleys and duration/word-count balance constraints.
    """
    n = len(paragraphs)
    if n == 0:
        return []

    total_words = sum(len(p[2].split()) for p in paragraphs)
    min_floor = 24 if is_image_source else 80
    if n <= 1 or total_words < max(min_floor, min_words_per_skill if not is_image_source else 24):
        _, hint = _detect_explicit_cue(paragraphs[0][2])
        return [(paragraphs, hint)]

    # For dense images/slides with explicit visual headings, split directly on headings
    if is_image_source:
        heading_indices = [
            i for i, p in enumerate(paragraphs) if _IMAGE_HEADING_RE.match(p[2].strip())
        ]
        if len(heading_indices) >= 2:
            chosen_h = sorted(set([0, *heading_indices, n]))
            # Drop empty/tiny leading preamble if heading_indices[0] == 0
            chosen_h = [c for idx_c, c in enumerate(chosen_h) if idx_c == 0 or c != chosen_h[idx_c - 1]]
            groups_h: list[tuple[list[tuple[float, float, str]], str | None]] = []
            for a, b in zip(chosen_h, chosen_h[1:], strict=False):
                if len(groups_h) >= max_skills:
                    prev_paras, prev_hint = groups_h[-1]
                    groups_h[-1] = (prev_paras + paragraphs[a:b], prev_hint)
                else:
                    _, h_hint = _detect_explicit_cue(paragraphs[a][2])
                    groups_h.append((paragraphs[a:b], h_hint))
            return groups_h

    if n <= 2:
        _, hint = _detect_explicit_cue(paragraphs[0][2])
        return [(paragraphs, hint)]

    # Decide target skill count deterministically from transcript length
    divisor = 120 if is_image_source else 550
    suggested_max = max(2, min(max_skills, max(2, round(total_words / divisor) + 1)))
    if not is_image_source:
        if total_words < 450:
            suggested_max = min(suggested_max, 3)
        elif total_words < 1600:
            suggested_max = min(suggested_max, 5)
    target_k = min(max_skills, suggested_max)

    para_tokens = [_tokenize_content(p[2]) for p in paragraphs]
    _, idf = _build_tfidf_vectors(para_tokens)

    # Sliding-window TextTiling similarity across each gap i (between para i-1 and para i)
    win = 2 if n >= 6 else 1
    sims: list[float] = [1.0] * n
    for i in range(1, n):
        left_toks = [t for j in range(max(0, i - win), i) for t in para_tokens[j]]
        right_toks = [t for j in range(i, min(n, i + win)) for t in para_tokens[j]]
        left_tf = Counter(left_toks)
        right_tf = Counter(right_toks)
        l_vec = {t: (c / max(1, len(left_toks))) * idf.get(t, 1.0) for t, c in left_tf.items()}
        r_vec = {t: (c / max(1, len(right_toks))) * idf.get(t, 1.0) for t, c in right_tf.items()}
        sims[i] = _cosine_similarity(l_vec, r_vec)

    # Compute TextTiling depth scores
    depths: list[float] = [0.0] * n
    for i in range(1, n):
        left_peak = sims[i]
        for j in range(i - 1, 0, -1):
            if sims[j] >= left_peak:
                left_peak = sims[j]
            else:
                break
        right_peak = sims[i]
        for j in range(i + 1, n):
            if sims[j] >= right_peak:
                right_peak = sims[j]
            else:
                break
        depths[i] = max(0.0, (left_peak - sims[i]) + (right_peak - sims[i]))

    max_depth = max(depths[1:], default=1.0) or 1.0

    # Combine lexical valley depth + spoken transition cues + long-pause bonus
    boundary_scores: list[tuple[float, int, str | None]] = []
    cue_hints: dict[int, str | None] = {}
    _, first_hint = _detect_explicit_cue(paragraphs[0][2])
    cue_hints[0] = first_hint

    for i in range(1, n):
        cue_score, hint = _detect_explicit_cue(paragraphs[i][2])
        cue_hints[i] = hint
        lexical_score = (depths[i] / max_depth) * 1.0 + (1.0 - sims[i]) * 0.45
        pause_gap = max(0.0, paragraphs[i][0] - paragraphs[i - 1][1])
        pause_bonus = 0.35 if pause_gap >= 3.5 else 0.0
        combined = lexical_score + cue_score + pause_bonus
        boundary_scores.append((combined, i, hint))

    # Greedily select top non-crowded boundaries respecting min_words_per_skill
    prefix_words = [0]
    for p in paragraphs:
        prefix_words.append(prefix_words[-1] + len(p[2].split()))

    eff_min_words = max(
        min(min_words_per_skill, max(45, total_words // max(2, target_k + 1))),
        total_words // max(1, target_k * 3) if total_words >= 1500 else 0,
    )
    chosen: list[int] = [0, n]

    for score, idx, _hint in sorted(boundary_scores, key=lambda x: (-x[0], x[1])):
        if len(chosen) - 1 >= target_k:
            break
        # Require a meaningful boundary score unless we have very few skills yet
        if score < 0.72 and (len(chosen) - 1) >= 2:
            continue

        # Find enclosing segment [lo, hi)
        lo = max(c for c in chosen if c < idx)
        hi = min(c for c in chosen if c > idx)
        left_w = prefix_words[idx] - prefix_words[lo]
        right_w = prefix_words[hi] - prefix_words[idx]
        if left_w >= eff_min_words and right_w >= eff_min_words:
            chosen.append(idx)
            chosen.sort()

    groups: list[tuple[list[tuple[float, float, str]], str | None]] = []
    for a, b in zip(chosen, chosen[1:], strict=False):
        groups.append((paragraphs[a:b], cue_hints.get(a)))
    return groups


def _extract_topic_keywords(
    topic_texts: list[str],
    topic_idx: int,
    top_n: int = 8,
) -> tuple[list[str], list[str]]:
    """Return (top_keywords, top_bigrams) discriminative for topic_idx via TF-IDF."""
    all_unigrams = [_tokenize_content(t) for t in topic_texts]
    uni_vecs, _ = _build_tfidf_vectors(all_unigrams)

    # Bigrams using raw lowercased non-stopword adjacent pairs (excluding noise & repeats)
    all_bigrams: list[list[str]] = []
    for text in topic_texts:
        raw = re.findall(r"[A-Za-z][A-Za-z0-9\-]{1,}", text.lower())
        bgs: list[str] = []
        for a, b in zip(raw, raw[1:], strict=False):
            if a == b or a in _STOPWORDS or b in _STOPWORDS:
                continue
            if a in _TITLE_NOISE_WORDS or b in _TITLE_NOISE_WORDS:
                continue
            if len(a) < 2 or len(b) < 2:
                continue
            bgs.append(f"{a} {b}")
        all_bigrams.append(bgs)
    bi_vecs, _ = _build_tfidf_vectors(all_bigrams)

    # Prefer bigrams that appear at least twice OR have high TF-IDF
    bi_counts = Counter(all_bigrams[topic_idx])
    ranked_bi = sorted(
        bi_vecs[topic_idx].items(),
        key=lambda kv: (-(kv[1] * (1.5 if bi_counts[kv[0]] >= 2 else 0.85)), kv[0]),
    )
    top_bigrams = [bg for bg, _ in ranked_bi[:6]]

    ranked_uni = sorted(uni_vecs[topic_idx].items(), key=lambda kv: (-kv[1], kv[0]))
    top_unis = [u for u, _ in ranked_uni if u not in _TITLE_NOISE_WORDS][:top_n]

    merged: list[str] = []
    seen: set[str] = set()
    for term in [*top_bigrams[:4], *top_unis]:
        if term not in seen and not any(term in m for m in merged if " " in m):
            seen.add(term)
            merged.append(term)
        if len(merged) >= top_n:
            break
    return merged, top_bigrams


def _smart_title_case(phrase: str) -> str:
    minor = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "vs", "with"}
    acronyms = {"ai", "api", "b2b", "b2c", "cli", "cpu", "crm", "cta", "dm", "dms", "esp", "gpu", "gtm", "icp", "kv", "llm", "llms", "mcp", "moe", "mps", "ocr", "sdr", "sdrs", "sop", "srt", "tam", "ui", "url", "ux", "vad", "vtt"}
    special_case = {"linkedin": "LinkedIn", "youtube": "YouTube", "chatgpt": "ChatGPT", "openai": "OpenAI", "github": "GitHub", "inmail": "InMail", "inmails": "InMails"}
    words = phrase.split()
    out: list[str] = []
    for i, w in enumerate(words):
        low = w.lower()
        if low in special_case:
            out.append(special_case[low])
        elif low in acronyms:
            out.append(low.upper())
        elif not w.isupper() and any(c.isupper() for c in w[1:]):
            out.append(w)  # preserve CamelCase like PagedAttention / SGLang
        elif i > 0 and low in minor:
            out.append(low)
        else:
            out.append(w.capitalize())
    return " ".join(out)


def _normalize_banner_key(text: str) -> str:
    cleaned = _SECTION_BANNER_RE.sub("", text)
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
    # Strip trailing standalone page numbers (e.g. "learn linkedin outreach in 2027 4")
    cleaned = re.sub(r"\s+\d{1,2}$", "", cleaned).strip()
    return cleaned


def _detect_running_headers(
    topic_groups: list[tuple[list[tuple[float, float, str]], str | None]],
) -> tuple[set[str], str | None]:
    """Detect repeated page/slide banners across multi-image groups (e.g. deck title on every slide)."""
    if len(topic_groups) < 2:
        return set(), None

    counts: Counter[str] = Counter()
    display_map: dict[str, str] = {}
    for grp_paras, _ in topic_groups:
        seen_in_group: set[str] = set()
        for _, _, text in grp_paras[:4]:
            stripped = text.strip()
            if _IMAGE_MARKER_LINE_RE.match(stripped):
                continue
            # Split off trailing "— 4 SECTION 06" tails when checking for running banners
            head_part = re.split(r"\s+—\s+", stripped, maxsplit=1)[0].strip()
            if not (6 <= len(head_part) <= 75):
                continue
            key = _normalize_banner_key(head_part)
            if len(key.split()) < 2 or key in seen_in_group:
                continue
            seen_in_group.add(key)
            counts[key] += 1
            if key not in display_map or (not head_part.isupper() and display_map[key].isupper()):
                display_map[key] = head_part

    threshold = max(2, int(len(topic_groups) * 0.4))
    running = {k for k, c in counts.items() if c >= threshold}
    top_banner: str | None = None
    if running:
        best_key = max(running, key=lambda k: (counts[k], len(k)))
        top_banner = _smart_title_case(display_map[best_key])
    return running, top_banner


def _clean_visual_heading_candidate(raw: str) -> str | None:
    text = raw.strip()
    if not text:
        return None
    # If SECTION/PART markers appear, focus on the clean title text AFTER the last marker
    sec_matches = list(_SECTION_BANNER_RE.finditer(text))
    if sec_matches:
        after_last = text[sec_matches[-1].end() :].strip(" —-:|0123456789")
        if len(after_last) >= 6:
            text = after_last
        else:
            text = _SECTION_BANNER_RE.sub(" ", text)

    text = re.sub(r"^\s*(?:[-•*▪◦●‣]|\d+[.)]|#{1,3}|\d{1,2}\s*[—\-:|])\s*", "", text)
    text = re.sub(r"\s+—\s+\d{1,2}\b", " ", text)
    text = re.sub(r"\s+—\s+", " & ", text)
    text = re.sub(r"^[\s—\-:&|]+|[\s—\-:&|]+$", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text or len(text) < 4:
        return None
    # Reject lines that look like pure numbers, currency tables, or URLs
    if re.match(r"^[\d$€%,.\s\-/]+$", text) or "http://" in text or "https://" in text:
        return None

    # Cleanly trim overly long multi-column headings without leaving dangling words
    dangling = {
        "a", "an", "and", "at", "before", "by", "delete", "for", "from", "her", "his",
        "in", "into", "my", "of", "on", "once", "or", "our", "pitch", "that", "the",
        "their", "to", "with", "your", "&",
    }
    words = text.split()
    if len(words) > 10:
        first_clause = re.split(r"[.!?]", text, maxsplit=1)[0].strip()
        fc_words = first_clause.split()
        if 3 <= len(fc_words) <= 10:
            words = fc_words
        else:
            words = words[:9]
    while len(words) > 2 and words[-1].lower() in dangling:
        words.pop()
    while len(words) > 2 and words[0].isdigit():
        words.pop(0)
    if len(words) < 2:
        return None
    return _smart_title_case(" ".join(words))


def _extract_contextual_heading(
    grp_paras: list[tuple[float, float, str]],
    running_headers: set[str],
) -> str | None:
    """Extract the most informative contextual title directly from the photo/topic content."""
    content_paras = [
        p[2].strip()
        for p in grp_paras
        if p[2].strip() and not _IMAGE_MARKER_LINE_RE.match(p[2].strip())
    ]
    if not content_paras:
        return None

    # Pass 1: Look in the first 4 blocks for an explicit SECTION / heading line (ignoring running banners)
    for idx, line in enumerate(content_paras[:4]):
        head_part = re.split(r"\s+—\s+", line, maxsplit=1)[0].strip()
        if _normalize_banner_key(head_part) in running_headers:
            # If the running banner line also carries a SECTION heading after "—", inspect the remainder
            if "—" in line and _SECTION_BANNER_RE.search(line):
                after = line.split("—", 1)[1].strip()
                cleaned_after = _clean_visual_heading_candidate(after)
                if cleaned_after and len(cleaned_after.split()) >= 2:
                    return cleaned_after
            continue

        if _SECTION_BANNER_RE.search(line):
            cleaned = _clean_visual_heading_candidate(line)
            if cleaned and len(cleaned.split()) >= 2:
                return cleaned
            # If this line was ONLY "SECTION 06 — SECTION 07", check the very next block!
            if idx + 1 < len(content_paras):
                nxt = _clean_visual_heading_candidate(content_paras[idx + 1])
                if nxt and len(nxt.split()) >= 2:
                    return nxt

    # Pass 2: Short title-like first non-banner block (e.g. slide cover headline)
    for line in content_paras[:3]:
        if _normalize_banner_key(line) in running_headers:
            continue
        if 8 <= len(line) <= 78 and not line.endswith("."):
            cleaned = _clean_visual_heading_candidate(line)
            if cleaned and 2 <= len(cleaned.split()) <= 9:
                return cleaned

    return None


def _load_naming_memory(memory_path: Path | None) -> dict[str, Any]:
    if memory_path is None or not memory_path.exists():
        return {"filename_style": "contextual", "overrides": []}
    try:
        data = json.loads(memory_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("filename_style", "contextual")
            data.setdefault("overrides", [])
            return data
    except Exception:
        pass
    return {"filename_style": "contextual", "overrides": []}


def record_naming_memory(
    memory_path: Path,
    *,
    keywords: list[str],
    title: str,
    slug: str,
    filename: str,
) -> None:
    """Persist a user's skill naming preference into local naming memory."""
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    mem = _load_naming_memory(memory_path)
    overrides: list[dict[str, Any]] = list(mem.get("overrides") or [])
    kw_set = sorted({k.lower() for k in keywords[:6] if k})
    entry = {
        "keywords": kw_set,
        "title": title,
        "slug": slug,
        "filename": sanitize_skill_filename(filename),
    }
    # Update existing entry with matching slug or keyword signature
    replaced = False
    for i, existing in enumerate(overrides):
        if existing.get("slug") == slug or (kw_set and existing.get("keywords") == kw_set):
            overrides[i] = entry
            replaced = True
            break
    if not replaced:
        overrides.append(entry)
    mem["overrides"] = overrides[-200:]
    memory_path.write_text(json.dumps(mem, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _match_naming_memory(
    memory: dict[str, Any],
    keywords: list[str],
) -> dict[str, Any] | None:
    kw_set = {k.lower() for k in keywords[:6] if k}
    if len(kw_set) < 2:
        return None
    best: dict[str, Any] | None = None
    best_overlap = 0.0
    for entry in memory.get("overrides") or []:
        e_kws = {str(k).lower() for k in (entry.get("keywords") or [])}
        if len(e_kws) < 2:
            continue
        overlap = len(kw_set & e_kws) / max(1, len(kw_set | e_kws))
        if overlap >= 0.65 and overlap > best_overlap:
            best_overlap = overlap
            best = entry
    return best


def _derive_topic_title(
    cue_hint: str | None,
    keywords: list[str],
    bigrams: list[str],
    index: int,
    *,
    visual_heading: str | None = None,
) -> str:
    if visual_heading:
        return visual_heading

    # Only accept a spoken cue hint if it carries genuine topical words (not generic filenames or filler)
    valid_hint: str | None = None
    if cue_hint and not _is_generic_filename(cue_hint):
        hint_words = [w.lower() for w in re.findall(r"[A-Za-z0-9\-]+", cue_hint)]
        meaningful = [w for w in hint_words if w not in _STOPWORDS and w not in _TITLE_NOISE_WORDS and len(w) >= 2]
        if meaningful and len(meaningful) >= max(1, len(hint_words) // 2):
            valid_hint = cue_hint

    if valid_hint and len(valid_hint.split()) >= 2:
        return _smart_title_case(valid_hint)
    if valid_hint and keywords:
        extra = next((k for k in keywords if valid_hint.lower() not in k.lower()), None)
        if extra:
            return _smart_title_case(f"{valid_hint} & {extra}")
        return _smart_title_case(valid_hint)
    if len(bigrams) >= 2:
        b1 = bigrams[0]
        b2 = next((b for b in bigrams[1:] if not set(b1.split()) & set(b.split())), None)
        if b2:
            return _smart_title_case(f"{b1} & {b2}")
        return _smart_title_case(b1)
    if keywords:
        return _smart_title_case(" & ".join(keywords[:2]))
    return f"Topic {index + 1}"


def _extract_sentences(text: str) -> list[str]:
    parts = _SENTENCE_SPLIT_RE.split(re.sub(r"\s+", " ", text).strip())
    return [p.strip() for p in parts if len(p.strip().split()) >= 5]


def _extract_steps_and_rules(text: str) -> tuple[list[str], list[str]]:
    sentences = _extract_sentences(text)
    steps: list[str] = []
    rules: list[str] = []
    seen_norm: set[str] = set()

    for s in sentences:
        if len(s) > 280:
            continue
        norm = s.lower()
        if norm in seen_norm:
            continue
        is_rule = bool(_RULE_SENTENCE_RE.search(s))
        is_action = bool(_ACTION_SENTENCE_RE.search(s))

        if is_rule and len(rules) < 6:
            seen_norm.add(norm)
            rules.append(s)
        elif is_action and len(steps) < 7:
            seen_norm.add(norm)
            steps.append(s)

    # Fallback: if no explicit imperative steps were detected, pick top informative sentences
    if not steps and sentences:
        ranked = sorted(
            [s for s in sentences if 40 <= len(s) <= 240 and s.lower() not in seen_norm],
            key=lambda s: -len(set(_tokenize_content(s))),
        )
        steps = ranked[:4]

    return steps, rules


def _extract_tools_and_metrics(text: str) -> tuple[list[str], list[str]]:
    tool_counts: Counter[str] = Counter()

    for m in _DOMAIN_RE.findall(text):
        tool_counts[m.lower()] += 3

    for m in _ACRONYM_OR_TECH_RE.findall(text):
        if m.lower() not in _STOPWORDS and len(m) >= 2:
            tool_counts[m] += 2

    for m in _PROPER_PHRASE_RE.findall(text):
        cleaned = m.strip()
        words = cleaned.split()
        if all(w.lower() not in _STOPWORDS for w in words) and len(cleaned) >= 3:
            tool_counts[cleaned] += 1

    # Filter noisy single-occurrence generic capitalized words
    noise = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
             "January", "February", "March", "April", "June", "July", "August", "September",
             "October", "November", "December", "Jesus", "Okay", "Yeah", "Right", "Well",
             "First", "Second", "Third", "Fourth", "Fifth", "Next", "Then", "Now"}
    tools = [
        name
        for name, count in tool_counts.most_common(12)
        if name not in noise and (count >= 2 or "." in name or any(c.isupper() for c in name[1:]))
    ][:8]

    metrics_seen: set[str] = set()
    metrics: list[str] = []
    for m in _METRIC_RE.findall(text):
        val = re.sub(r"\s+", " ", m).strip()
        key = val.lower()
        if key not in metrics_seen:
            metrics_seen.add(key)
            metrics.append(val)
        if len(metrics) >= 10:
            break

    return tools, metrics


def _render_skill_markdown(
    skill: TopicSkill,
    *,
    source_title: str,
    source_url: str | None,
    channel: str | None,
) -> str:
    safe_desc = skill.description.replace('"', "'")
    lines = [
        "---",
        f"name: {skill.slug}",
        f'description: "{safe_desc}"',
        "---",
        "",
        f"# {skill.title}",
        "",
    ]

    meta_bits = [f"**Source:** {source_title}"]
    if channel:
        meta_bits.append(f"**Author:** {channel}")
    meta_bits.append(f"**Timestamp:** `{skill.start_formatted}` – `{skill.end_formatted}`")
    if source_url:
        meta_bits.append(f"**Link:** {source_url}")
    lines.append("> " + " · ".join(meta_bits))
    lines.append("")

    lines.extend(["## When to Use This Skill", ""])
    for trigger in skill.when_to_use:
        lines.append(f"- {trigger}")
    lines.append("")

    if skill.keywords:
        lines.extend(["## Core Concepts & Keywords", ""])
        lines.append(", ".join(f"`{kw}`" for kw in skill.keywords))
        lines.append("")

    if skill.steps:
        lines.extend(["## Actionable Workflow & Key Points", ""])
        for i, step in enumerate(skill.steps, start=1):
            lines.append(f"{i}. {step}")
        lines.append("")

    if skill.rules:
        lines.extend(["## Rules, Guardrails & Thresholds", ""])
        for rule in skill.rules:
            lines.append(f"- {rule}")
        lines.append("")

    if skill.tools or skill.metrics:
        lines.extend(["## Referenced Tools, Terms & Metrics", ""])
        if skill.tools:
            lines.append(f"- **Tools & Concepts:** {', '.join(f'`{t}`' for t in skill.tools)}")
        if skill.metrics:
            lines.append(f"- **Key Numbers:** {', '.join(f'`{m}`' for m in skill.metrics)}")
        lines.append("")

    lines.extend(["## Source Excerpts", ""])
    for ex in skill.excerpts:
        lines.append(f"**[{ex['ts']}]** {ex['text']}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _render_index_markdown(bundle: SkillBundle) -> str:
    lines = [
        f"# Skills Extracted from: {bundle.source_title}",
        "",
    ]
    if bundle.channel:
        lines.append(f"- **Channel / Author:** {bundle.channel}")
    if bundle.source_url:
        lines.append(f"- **Source:** {bundle.source_url}")
    if bundle.duration_formatted:
        lines.append(f"- **Duration:** {bundle.duration_formatted}")
    lines.append(f"- **Skills Generated:** {bundle.skill_count} (deterministic topic parser)")
    lines.extend(["", "## Topic Skills", "", "| # | Skill | Time Range | Words | Key Topics |", "| --- | --- | --- | --- | --- |"])

    for idx, sk in enumerate(bundle.skills, start=1):
        kw_str = ", ".join(sk.keywords[:4])
        fname = sk.filename or "SKILL.md"
        lines.append(
            f"| {idx} | [{sk.title}]({sk.slug}/{fname}) (`{sk.slug}/{fname}`) | "
            f"`{sk.start_formatted}`–`{sk.end_formatted}` | {sk.word_count} | {kw_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def extract_skills(
    result: TranscriptResult,
    *,
    max_skills: int = 8,
    min_words_per_skill: int = 110,
    memory_path: Path | None = None,
) -> SkillBundle:
    """Deterministically parse a video or image transcript into context-named Agent Skills."""
    is_img = (result.metadata.extractor or "").lower() == "image-ocr"
    raw_paras = (
        [(seg.start, seg.text.strip()) for seg in result.segments if seg.text.strip()]
        if is_img
        else group_segments_into_paragraphs(result.segments)
    )
    if not raw_paras:
        return SkillBundle(
            source_title=result.metadata.title,
            source_url=result.metadata.webpage_url or (result.metadata.source if result.metadata.is_url else None),
            channel=result.metadata.channel,
            duration_formatted=(
                format_timestamp(result.metadata.duration_seconds)
                if result.metadata.duration_seconds is not None
                else None
            ),
            skill_count=0,
            skills=[],
            index_markdown=f"# Skills Extracted from: {result.metadata.title}\n\nNo transcript segments found.\n",
        )

    # Compute end timestamps for each paragraph
    last_end = (
        result.segments[-1].end
        if result.segments
        else (result.metadata.duration_seconds or raw_paras[-1][0] + 5.0)
    )
    paragraphs: list[tuple[float, float, str]] = []
    for i, (start_ts, text) in enumerate(raw_paras):
        end_ts = raw_paras[i + 1][0] if i + 1 < len(raw_paras) else max(last_end, start_ts + 1.0)
        paragraphs.append((start_ts, end_ts, text))

    # max_skills <= 0 means unlimited (auto-detect all topics/headings)
    eff_max_skills = len(paragraphs) if max_skills <= 0 else max(1, max_skills)
    eff_min_words = min(min_words_per_skill, 20) if is_img else max(30, min_words_per_skill)
    topic_groups = _segment_paragraphs_into_topics(
        paragraphs,
        max_skills=eff_max_skills,
        min_words_per_skill=eff_min_words,
        is_image_source=is_img,
    )

    running_headers, series_banner = _detect_running_headers(topic_groups)
    memory = _load_naming_memory(memory_path)

    # Strip "Image N: screenshot-..." marker lines from keyword analysis so filenames don't pollute keywords
    topic_texts = [
        " ".join(p[2] for p in grp if not _IMAGE_MARKER_LINE_RE.match(p[2].strip()))
        for grp, _ in topic_groups
    ]
    source_url = result.metadata.webpage_url or (
        result.metadata.source if result.metadata.is_url else None
    )

    effective_source_title = result.metadata.title
    if is_img and _is_generic_filename(effective_source_title):
        if series_banner:
            effective_source_title = series_banner
        elif topic_groups:
            first_h = _extract_contextual_heading(topic_groups[0][0], running_headers)
            if first_h:
                effective_source_title = first_h

    skills: list[TopicSkill] = []
    used_slugs: set[str] = set()

    for idx, ((grp_paras, cue_hint), full_topic_text) in enumerate(zip(topic_groups, topic_texts, strict=True)):
        keywords, bigrams = _extract_topic_keywords(topic_texts, idx, top_n=8)
        visual_heading = _extract_contextual_heading(grp_paras, running_headers) if is_img else None
        mem_hit = _match_naming_memory(memory, keywords)

        if mem_hit and mem_hit.get("title"):
            title = str(mem_hit["title"])
        else:
            title = _derive_topic_title(
                cue_hint,
                keywords,
                bigrams,
                idx,
                visual_heading=visual_heading,
            )

        base_slug = (
            slugify(str(mem_hit["slug"]), max_len=52)
            if mem_hit and mem_hit.get("slug")
            else (slugify(title, max_len=52) or f"topic-{idx + 1}")
        )
        slug = base_slug
        suffix = 2
        while slug in used_slugs:
            slug = f"{base_slug}-{suffix}"
            suffix += 1
        used_slugs.add(slug)

        # Always assign a context-relevant .md filename (never generic SKILL.md)
        if mem_hit and mem_hit.get("filename") and mem_hit["filename"] != "SKILL.md":
            filename = sanitize_skill_filename(str(mem_hit["filename"]))
            if suffix > 2:
                filename = f"{Path(filename).stem}-{suffix - 1}.md"
        else:
            filename = sanitize_skill_filename(f"{slug}.md")

        start_s = grp_paras[0][0]
        end_s = grp_paras[-1][1]
        start_fmt = format_timestamp(start_s)
        end_fmt = format_timestamp(end_s)

        steps, rules = _extract_steps_and_rules(full_topic_text)
        tools, metrics = _extract_tools_and_metrics(full_topic_text)

        kw_preview = ", ".join(keywords[:5]) if keywords else title.lower()
        description = (
            f"Apply {title} practices from '{effective_source_title}'. "
            f"Covers {kw_preview}."
        )

        when_to_use = [
            f"When working on or troubleshooting **{title.lower()}**.",
        ]
        if keywords[:4]:
            when_to_use.append(
                f"When the user asks about {', '.join(f'`{k}`' for k in keywords[:4])}."
            )
        if tools[:3]:
            when_to_use.append(
                f"When configuring or evaluating {', '.join(f'`{t}`' for t in tools[:3])}."
            )

        excerpts = [
            {"start": round(p[0], 2), "ts": format_timestamp(p[0]), "text": p[2]}
            for p in grp_paras
            if not _IMAGE_MARKER_LINE_RE.match(p[2].strip())
        ]

        skill = TopicSkill(
            slug=slug,
            title=title,
            description=description,
            start_seconds=round(start_s, 2),
            end_seconds=round(end_s, 2),
            start_formatted=start_fmt,
            end_formatted=end_fmt,
            word_count=len(full_topic_text.split()),
            keywords=keywords,
            when_to_use=when_to_use,
            steps=steps,
            rules=rules,
            tools=tools,
            metrics=metrics,
            excerpts=excerpts,
            filename=filename,
        )
        skill.markdown = _render_skill_markdown(
            skill,
            source_title=effective_source_title,
            source_url=source_url,
            channel=result.metadata.channel,
        )
        skills.append(skill)

    dur = result.metadata.duration_seconds
    if dur is None and not is_img and result.segments:
        dur = result.segments[-1].end

    bundle = SkillBundle(
        source_title=effective_source_title,
        source_url=source_url,
        channel=result.metadata.channel,
        duration_formatted=format_timestamp(dur) if dur is not None else None,
        skill_count=len(skills),
        skills=skills,
    )
    bundle.index_markdown = _render_index_markdown(bundle)
    return bundle


def load_transcript_result(path: Path) -> TranscriptResult:
    """Load a TranscriptResult from a transcript directory or transcript.json file."""
    target = path.expanduser().resolve()
    json_path = target / "transcript.json" if target.is_dir() else target
    if not json_path.exists():
        raise FileNotFoundError(f"Transcript JSON not found: {json_path}")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    meta_raw = data.get("metadata") or {}
    meta = VideoMetadata(
        source=meta_raw.get("source") or str(json_path),
        title=meta_raw.get("title") or json_path.parent.name,
        is_url=bool(meta_raw.get("is_url", False)),
        channel=meta_raw.get("channel"),
        duration_seconds=meta_raw.get("duration_seconds"),
        upload_date=meta_raw.get("upload_date"),
        video_id=meta_raw.get("video_id"),
        extractor=meta_raw.get("extractor"),
        webpage_url=meta_raw.get("webpage_url"),
    )
    segments = [
        TranscriptSegment(
            start=float(s.get("start", 0.0)),
            end=float(s.get("end", 0.0)),
            text=str(s.get("text", "")),
        )
        for s in (data.get("segments") or [])
        if str(s.get("text", "")).strip()
    ]
    return TranscriptResult(
        metadata=meta,
        segments=segments,
        method=str(data.get("method") or ""),
        language=data.get("language"),
        model=data.get("model"),
    )


def sanitize_skill_filename(raw: str) -> str:
    """Normalize a user-supplied skill markdown filename safely (always ending in .md)."""
    cleaned = Path(raw.strip()).name
    if cleaned.lower().endswith(".md"):
        stem = cleaned[:-3]
    else:
        stem = cleaned
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")
    if not stem:
        return "SKILL.md"
    if stem.upper() == "SKILL":
        return "SKILL.md"
    return f"{stem[:80]}.md"


def load_skill_bundle(skills_dir: Path) -> SkillBundle | None:
    """Load a persisted SkillBundle from skills_dir/skills.json if present."""
    manifest_path = skills_dir / "skills.json"
    if not manifest_path.exists():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        skills: list[TopicSkill] = []
        for raw_sk in data.get("skills") or []:
            skills.append(
                TopicSkill(
                    slug=str(raw_sk.get("slug") or "skill"),
                    title=str(raw_sk.get("title") or "Untitled Skill"),
                    description=str(raw_sk.get("description") or ""),
                    start_seconds=float(raw_sk.get("start_seconds") or 0.0),
                    end_seconds=float(raw_sk.get("end_seconds") or 0.0),
                    start_formatted=str(raw_sk.get("start_formatted") or "00:00"),
                    end_formatted=str(raw_sk.get("end_formatted") or "00:00"),
                    word_count=int(raw_sk.get("word_count") or 0),
                    keywords=list(raw_sk.get("keywords") or []),
                    when_to_use=list(raw_sk.get("when_to_use") or []),
                    steps=list(raw_sk.get("steps") or []),
                    rules=list(raw_sk.get("rules") or []),
                    tools=list(raw_sk.get("tools") or []),
                    metrics=list(raw_sk.get("metrics") or []),
                    excerpts=list(raw_sk.get("excerpts") or []),
                    filename=sanitize_skill_filename(str(raw_sk.get("filename") or "SKILL.md")),
                    markdown=str(raw_sk.get("markdown") or ""),
                )
            )
        bundle = SkillBundle(
            source_title=str(data.get("source_title") or ""),
            source_url=data.get("source_url"),
            channel=data.get("channel"),
            duration_formatted=data.get("duration_formatted"),
            skill_count=len(skills),
            skills=skills,
            index_markdown=str(data.get("index_markdown") or ""),
        )
        if not bundle.index_markdown:
            bundle.index_markdown = _render_index_markdown(bundle)
        return bundle
    except Exception:
        return None


def rename_skill_in_bundle(
    bundle: SkillBundle,
    index: int,
    *,
    title: str | None = None,
    slug: str | None = None,
    filename: str | None = None,
) -> TopicSkill:
    """Rename a skill's title, folder slug, and/or .md filename inside a SkillBundle."""
    if index < 0 or index >= len(bundle.skills):
        raise IndexError(f"Skill index out of range: {index}")

    sk = bundle.skills[index]
    other_slugs = {s.slug for i, s in enumerate(bundle.skills) if i != index}

    if title is not None:
        cleaned_title = re.sub(r"[\r\n]+", " ", title).strip()
        if cleaned_title:
            sk.title = cleaned_title[:160]

    if filename is not None:
        sk.filename = sanitize_skill_filename(filename)

    if slug is not None:
        base_slug = slugify(slug, max_len=64) or sk.slug
        new_slug = base_slug
        suffix = 2
        while new_slug in other_slugs:
            new_slug = f"{base_slug}-{suffix}"
            suffix += 1
        sk.slug = new_slug
    elif filename is not None and sk.filename != "SKILL.md":
        # Keep folder slug aligned cleanly when user renames only the .md file
        stem_slug = slugify(Path(sk.filename).stem, max_len=64)
        if stem_slug and stem_slug not in other_slugs:
            sk.slug = stem_slug

    # Update frontmatter name + primary heading inside skill.markdown
    if sk.markdown:
        md = re.sub(r"(?m)^name:\s*.*$", f"name: {sk.slug}", sk.markdown, count=1)
        md = re.sub(r"(?m)^#\s+.*$", f"# {sk.title}", md, count=1)
        sk.markdown = md
    else:
        sk.markdown = _render_skill_markdown(
            sk,
            source_title=bundle.source_title,
            source_url=bundle.source_url,
            channel=bundle.channel,
        )

    bundle.index_markdown = _render_index_markdown(bundle)
    return sk


def write_skill_bundle(bundle: SkillBundle, out_dir: Path) -> dict[str, Path]:
    """Write INDEX.md, skills.json, and <skill-slug>/<filename> files to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    # Remove stale skill subdirectories when slugs change
    active_slugs = {sk.slug for sk in bundle.skills}
    for existing in list(out_dir.iterdir()):
        if existing.is_dir() and existing.name not in active_slugs:
            shutil.rmtree(existing, ignore_errors=True)

    index_path = out_dir / "INDEX.md"
    index_path.write_text(bundle.index_markdown, encoding="utf-8")
    written["INDEX.md"] = index_path

    manifest_path = out_dir / "skills.json"
    manifest_path.write_text(
        json.dumps(bundle.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    written["skills.json"] = manifest_path

    for sk in bundle.skills:
        fname = sanitize_skill_filename(sk.filename or "SKILL.md")
        sk.filename = fname
        sk_dir = out_dir / sk.slug
        sk_dir.mkdir(parents=True, exist_ok=True)
        for old_md in sk_dir.glob("*.md"):
            if old_md.name != fname:
                old_md.unlink(missing_ok=True)
        sk_path = sk_dir / fname
        sk_path.write_text(sk.markdown, encoding="utf-8")
        written[f"{sk.slug}/{fname}"] = sk_path

    return written


def build_skill_bundle_zip(bundle: SkillBundle) -> bytes:
    """Build an in-memory .zip archive containing INDEX.md and <slug>/<filename> files."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("INDEX.md", bundle.index_markdown)
        for sk in bundle.skills:
            fname = sanitize_skill_filename(sk.filename or "SKILL.md")
            zf.writestr(f"{sk.slug}/{fname}", sk.markdown)
    return buf.getvalue()
