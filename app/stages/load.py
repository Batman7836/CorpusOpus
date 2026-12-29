from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument

from app.cache import DiskCache
from app.models import ChapterFilePair, ChapterInput

SUPPORTED_CHAPTER_EXTS = {".txt", ".md", ".docx"}

_STRIP_INVISIBLE_RE = re.compile(r"[\u00ad\ufeff\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_LATIN_DEHYPHEN_RE = re.compile(r"([A-Za-z])-\s*\r?\n\s*([A-Za-z])")

_PERSIAN_CHAR_MAP = str.maketrans(
    {
        "\u064a": "\u06cc",  # ي -> ی
        "\u0649": "\u06cc",  # ى -> ی
        "\u0643": "\u06a9",  # ك -> ک
        "\u0660": "\u06f0",
        "\u0661": "\u06f1",
        "\u0662": "\u06f2",
        "\u0663": "\u06f3",
        "\u0664": "\u06f4",
        "\u0665": "\u06f5",
        "\u0666": "\u06f6",
        "\u0667": "\u06f7",
        "\u0668": "\u06f8",
        "\u0669": "\u06f9",
    }
)

_PERSIAN_TO_ASCII_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_LANG_TOKEN_RE = re.compile(
    r"(?:^|[_\-\.\s])(?:en|eng|english|fa|fas|per|persian|farsi|ar|de|fr|es|src|source|tgt|target)(?=$|[_\-\.\s])",
    re.IGNORECASE,
)

# Terminal punctuation at end of paragraph (optionally followed by closing quotes/footnote digits)
_PARA_END_PUNCT_RE = re.compile(r'[.!?؟…:;]["”’»«\)\]]*[0-9۰-۹]{0,3}$')

# Standalone chapter or section headings that must never be merged into body paragraphs
_HEADING_START_RE = re.compile(
    r"^(?:"
    r"(?:chapter|part|section|book|prologue|epilogue|preface)\b"
    r"|(?:فصل|بخش|کتاب|مقدمه|پیشگفتار)\s+"
    r"|(?:[IVXLCDM]{1,6}|[0-9]{1,3}|[۰-۹]{1,3})[\.\-:]\s+"
    r")",
    re.IGNORECASE,
)

# Missing-space-after-punctuation repairs (preserves decimals, URLs, and abbreviations)
_LATIN_GLUED_PERIOD_RE = re.compile(r"(?<=[a-z]{2})(\.)([0-9]{0,3})(?=[A-Z][a-z])")
_LATIN_GLUED_BANG_Q_RE = re.compile(r"(?<=[A-Za-z])([!?])([0-9]{0,3})(?=[A-Z\"“])")
_LATIN_GLUED_QUOTE_END_RE = re.compile(r'([.!?]["”’\)\]])([0-9]{0,3})(?=[A-Z])')
_PERSIAN_GLUED_PUNCT_RE = re.compile(r"(?<=[\u0600-\u06ff]{2})([.!؟?])([0-9۰-۹]{0,3})(?=[\u0600-\u06ff«»\"\(])")
_PERSIAN_GLUED_QUOTE_END_RE = re.compile(r'([.!؟?][»«"\)\]])([0-9۰-۹]{0,3})(?=[\u0600-\u06ff])')


@dataclass
class PairingResult:
    pairs: list[ChapterFilePair]
    unmatched_src: list[str]
    unmatched_tgt: list[str]


def _fix_missing_space_after_punct(text: str, lang_code: str) -> str:
    if lang_code == "fa":
        text = _PERSIAN_GLUED_PUNCT_RE.sub(r"\1\2 ", text)
        text = _PERSIAN_GLUED_QUOTE_END_RE.sub(r"\1\2 ", text)
    else:
        text = _LATIN_GLUED_PERIOD_RE.sub(r"\1\2 ", text)
        text = _LATIN_GLUED_BANG_Q_RE.sub(r"\1\2 ", text)
        text = _LATIN_GLUED_QUOTE_END_RE.sub(r"\1\2 ", text)
    return text


def normalize_text(text: str, lang: str = "en") -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = _STRIP_INVISIBLE_RE.sub("", s)
    s = _LATIN_DEHYPHEN_RE.sub(r"\1\2", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]*\n[ \t]*", " ", s)
    s = re.sub(r"[ \t]{2,}", " ", s)

    lang_code = (lang or "en").lower().split("-")[0]
    if lang_code == "fa":
        s = s.translate(_PERSIAN_CHAR_MAP)
        # Convert Persian PDF double-parenthesis quotes ((...)) into proper guillemets «...»
        s = s.replace("((", "«").replace("))", "»")
        s = re.sub(r"[ \t]*\u200c+[ \t]*", "\u200c", s)

    s = re.sub(r"[ \t]+([,.;:?!،؛؟])", r"\1", s)
    s = _fix_missing_space_after_punct(s, lang_code)
    return s.strip()


def _rejoin_broken_paragraphs(paragraphs: list[str], lang: str = "en") -> list[str]:
    """Repair accidental mid-sentence paragraph breaks (e.g., from PDF page breaks or hard wraps)."""
    if len(paragraphs) <= 1:
        return paragraphs

    lang_code = (lang or "en").lower().split("-")[0]
    merged: list[str] = [paragraphs[0]]

    for curr in paragraphs[1:]:
        prev = merged[-1]
        if _PARA_END_PUNCT_RE.search(prev) or _HEADING_START_RE.match(curr):
            merged.append(curr)
            continue

        # Keep short titles/headings separate from the opening body paragraph
        is_prev_heading = _HEADING_START_RE.match(prev) is not None or (
            len(prev) < 60 and prev.isupper()
        )
        if is_prev_heading:
            merged.append(curr)
            continue

        starts_lower = bool(curr) and curr[0].islower()
        ends_clause_punct = prev.endswith((",", "،", "—", "–", "-"))
        long_unfinished_body = len(prev) >= 75

        if (
            ends_clause_punct
            or long_unfinished_body
            or (lang_code != "fa" and starts_lower and len(prev) >= 20)
        ):
            merged[-1] = f"{prev} {curr}"
        else:
            merged.append(curr)

    return merged


def _read_raw_paragraphs(path: Path) -> list[str]:
    ext = path.suffix.lower()
    if ext in (".txt", ".md"):
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
        # Support both blank-line paragraphs and single-newline separated exports
        if re.search(r"\r?\n[ \t]*\r?\n", raw):
            chunks = re.split(r"\r?\n[ \t]*\r?\n", raw)
        else:
            chunks = raw.splitlines()

        out: list[str] = []
        for chunk in chunks:
            cleaned = chunk.strip()
            if not cleaned:
                continue
            lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
            if len(lines) >= 2 and _HEADING_START_RE.match(lines[0]) and len(lines[0]) <= 120:
                out.append(lines[0])
                out.append("\n".join(lines[1:]))
            else:
                out.append(cleaned)
        return out

    if ext == ".docx":
        doc = DocxDocument(str(path))
        return [p.text.strip() for p in doc.paragraphs if p.text.strip()]

    raise ValueError(f"Unsupported chapter format: '{ext}'. Expected .txt, .md, or .docx.")


def load_chapter(path: Path, lang: str = "en") -> ChapterInput:
    """Load an already-cleaned chapter file and apply deterministic normalization."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Chapter file not found: {path}")

    raw_paras = _read_raw_paragraphs(path)
    normalized = [norm for p in raw_paras if (norm := normalize_text(p, lang=lang))]
    paragraphs = _rejoin_broken_paragraphs(normalized, lang=lang)

    return ChapterInput(
        filename=path.name,
        sha256=DiskCache.file_sha256(path),
        lang=lang,
        paragraphs=paragraphs,
        text="\n\n".join(paragraphs),
    )


def _natural_sort_key(text: str) -> list[int | str]:
    normalized = text.translate(_PERSIAN_TO_ASCII_DIGITS).lower()
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", normalized)]


def _normalize_stem(path: Path, extra_lang: str = "") -> str:
    stem = path.stem.translate(_PERSIAN_TO_ASCII_DIGITS).lower()
    if extra_lang:
        lang_re = re.compile(rf"(?:^|[_\-\.\s]){re.escape(extra_lang.lower())}(?=$|[_\-\.\s])")
        stem = lang_re.sub(" ", stem)
    stem = _LANG_TOKEN_RE.sub(" ", stem)
    stem = re.sub(r"[^a-z0-9\u0600-\u06ff]+", "_", stem).strip("_")
    stem = re.sub(r"\d+", lambda m: str(int(m.group(0))), stem)
    return stem


def _extract_chapter_number(path: Path) -> int | None:
    stem = path.stem.translate(_PERSIAN_TO_ASCII_DIGITS)
    nums = re.findall(r"\d+", stem)
    return int(nums[0]) if nums else None


def discover_chapter_files(path: Path) -> list[Path]:
    """Return a naturally sorted list of supported chapter files from a file or folder."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Path not found: {path}")
    if path.is_file():
        if path.suffix.lower() not in SUPPORTED_CHAPTER_EXTS:
            raise ValueError(f"Unsupported chapter file: {path.name}")
        return [path]
    files = [
        p
        for p in path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_CHAPTER_EXTS and not p.name.startswith(".")
    ]
    return sorted(files, key=lambda p: _natural_sort_key(p.name))


def pair_chapter_files(
    src_files: list[Path],
    tgt_files: list[Path],
    *,
    src_lang: str = "en",
    tgt_lang: str = "fa",
) -> PairingResult:
    """Pair pre-split source and target chapter files by normalized stem, then by chapter number."""
    src_sorted = sorted(src_files, key=lambda p: _natural_sort_key(p.name))
    tgt_sorted = sorted(tgt_files, key=lambda p: _natural_sort_key(p.name))

    if len(src_sorted) == 1 and len(tgt_sorted) == 1:
        s, t = src_sorted[0], tgt_sorted[0]
        label = _normalize_stem(s, src_lang) or s.stem
        return PairingResult(
            pairs=[
                ChapterFilePair(
                    chapter_index=0,
                    chapter_label=label,
                    src_filename=s.name,
                    tgt_filename=t.name,
                    src_path=str(s),
                    tgt_path=str(t),
                )
            ],
            unmatched_src=[],
            unmatched_tgt=[],
        )

    matched_raw: list[tuple[str, Path, Path]] = []
    used_src: set[Path] = set()
    used_tgt: set[Path] = set()

    tgt_by_stem: dict[str, list[Path]] = {}
    for t in tgt_sorted:
        tgt_by_stem.setdefault(_normalize_stem(t, tgt_lang), []).append(t)

    for s in src_sorted:
        stem = _normalize_stem(s, src_lang)
        candidates = [c for c in tgt_by_stem.get(stem, []) if c not in used_tgt]
        if candidates:
            t = candidates[0]
            matched_raw.append((stem or s.stem, s, t))
            used_src.add(s)
            used_tgt.add(t)

    rem_src = [s for s in src_sorted if s not in used_src]
    rem_tgt = [t for t in tgt_sorted if t not in used_tgt]

    tgt_by_num: dict[int, list[Path]] = {}
    for t in rem_tgt:
        num = _extract_chapter_number(t)
        if num is not None:
            tgt_by_num.setdefault(num, []).append(t)

    for s in rem_src:
        num = _extract_chapter_number(s)
        if num is None:
            continue
        candidates = [c for c in tgt_by_num.get(num, []) if c not in used_tgt]
        if len(candidates) == 1:
            t = candidates[0]
            matched_raw.append((f"ch{num:02d}", s, t))
            used_src.add(s)
            used_tgt.add(t)

    matched_raw.sort(key=lambda item: _natural_sort_key(item[1].name))

    pairs = [
        ChapterFilePair(
            chapter_index=idx,
            chapter_label=label,
            src_filename=s.name,
            tgt_filename=t.name,
            src_path=str(s),
            tgt_path=str(t),
        )
        for idx, (label, s, t) in enumerate(matched_raw)
    ]

    unmatched_src = [s.name for s in src_sorted if s not in used_src]
    unmatched_tgt = [t.name for t in tgt_sorted if t not in used_tgt]
    return PairingResult(pairs=pairs, unmatched_src=unmatched_src, unmatched_tgt=unmatched_tgt)