from __future__ import annotations

import inspect
import re
from functools import lru_cache
from typing import Protocol

from app.cache import DiskCache
from app.config import settings
from app.models import ChapterInput

SEGMENT_CACHE_VERSION = "segment_v3_rules_default"

# Abbreviations that never end a sentence on their own
_EN_ABBREV_ALWAYS = {
    "mr", "mrs", "ms", "dr", "prof", "st", "rev", "gen", "col", "lt", "capt", "sgt",
    "hon", "gov", "pres", "sen", "rep", "no", "nos", "vol", "vols", "ch", "chap",
    "p", "pp", "pg", "fig", "figs", "ed", "eds", "trans", "cf", "vs", "v", "ca", "c",
    "approx", "est", "dept", "univ", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
    "sep", "sept", "oct", "nov", "dec", "al", "op", "cit", "loc", "ibid", "viz",
    "bk", "bks", "sec", "secs", "art", "arts", "pt", "pts", "ser", "pl", "ms", "mss",
}

# Abbreviations that can legally end a sentence when followed by a new capitalized sentence
_EN_ABBREV_MAY_END = {
    "etc", "jr", "sr", "inc", "ltd", "co", "corp",
}

_EN_DOTTED_ALWAYS_RE = re.compile(r"(?:\be\.g\.|\bi\.e\.|\bet\s+al\.|\bop\.\s*cit\.)$", re.IGNORECASE)
_EN_DOTTED_MAY_END_RE = re.compile(r"(?:\bb\.c\.e?\.|\ba\.d\.|\bph\.d\.)$", re.IGNORECASE)
_EN_ORG_ABBREV_RE = re.compile(r"(?:\bu\.s\.a?\.|\bu\.k\.)$", re.IGNORECASE)
_EN_SINGLE_INITIAL_RE = re.compile(r"(?:^|[\s(\[\"“‘])[A-Z]\.$")

# Common words that reliably begin a new English sentence after U.S. / U.K.
_EN_SENTENCE_STARTERS = {
    "the", "a", "an", "it", "he", "she", "they", "we", "i", "this", "that", "these",
    "those", "there", "here", "in", "on", "at", "by", "for", "from", "to", "with",
    "but", "however", "yet", "still", "then", "after", "before", "when", "while",
    "during", "since", "although", "though", "as", "if", "all", "some", "many", "most",
    "no", "not", "such", "one", "two", "thus", "hence", "moreover", "furthermore",
}

# Common Persian abbreviations (era, pages, volumes, cross-references)
_FA_ABBREV_RE = re.compile(
    r"(?:^|[\s(\[«»\"])(?:ق\.?\s*م|هـ\.?\s*ش|ه\.?\s*ش|هـ\.?\s*ق|ه\.?\s*ق|ب\.?\s*م|ر\.?\s*ک|صص?|ج|م|ش|هـ|الخ|ت)\.$"
)

# Persian dialogue-attribution verbs that should stay attached to preceding ?/! quotes
_FA_DIALOGUE_VERBS = (
    "گفت", "پرسید", "پاسخ داد", "جواب داد", "فریاد زد", "داد زد",
    "زمزمه کرد", "ادامه داد", "افزود", "اضافه کرد", "توضیح داد", "نوشت",
)

# Leading numbering prefixes such as "1." or "II." or "۱۲."
_LEADING_INDEX_RE = re.compile(r"^(?:[0-9۰-۹]{1,3}|[IVXLCDM]{1,6})\.$")

_TERMINAL_END_RE = re.compile(r'[.!?؟…]["\'”’»«\)\]]*[0-9۰-۹]{0,3}$')
_ORPHAN_START_PUNCT_RE = re.compile(r'^["”’»«\)\]\.,;:!?؟]+(?:\s|$)')
_PURE_PUNCT_RE = re.compile(r'^[\s\W_]+$')
_SHORT_HEADING_RE = re.compile(
    r"^(?:(?:chapter|part|section|فصل|بخش)\b|(?:[IVXLCDM]{1,6}|[0-9]{1,3}|[۰-۹]{1,3})[\.\-:]\s+)",
    re.IGNORECASE,
)

# Candidate sentence boundary: terminator + optional closing quote/bracket + optional footnote digits + whitespace
_SPLIT_CANDIDATE_RE = re.compile(
    r'(?P<punct>\.{3}|…|[.!?؟])(?P<close>["\'”’»«\)\]]*)(?P<fn>[0-9۰-۹]{1,3})?(?P<space>\s+)'
)


class SentenceSplitterProtocol(Protocol):
    def split(self, text_or_texts: str | list[str]) -> list[str] | object: ...


def _select_ort_providers() -> list[str]:
    """Select GPU ONNX provider when available, otherwise cleanly default to CPU."""
    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
        preferred = [
            p
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in available
        ]
        return preferred or ["CPUExecutionProvider"]
    except Exception:
        return ["CPUExecutionProvider"]


@lru_cache(maxsize=4)
def get_segmenter(model_name: str = settings.default_sat_model) -> SentenceSplitterProtocol:
    """Load and cache an optional wtpsplit SaT singleton (CUDA FP16 if available, else ONNX CPU)."""
    from wtpsplit import SaT

    try:
        import torch

        if torch.cuda.is_available():
            sat = SaT(model_name)
            sat.half().to("cuda")
            return sat
    except Exception:
        pass

    providers = _select_ort_providers()
    try:
        return SaT(model_name, ort_providers=providers)
    except Exception:
        return SaT(model_name)


def _ends_with_abbreviation(left: str, right: str, lang_code: str) -> bool:
    s = left.rstrip()
    if not s.endswith("."):
        return False

    if s.endswith("...") or s.endswith(". . ."):
        return bool(right) and right[0].islower()

    if lang_code == "fa":
        return bool(_FA_ABBREV_RE.search(s))

    if _EN_DOTTED_ALWAYS_RE.search(s):
        return True

    if _EN_DOTTED_MAY_END_RE.search(s):
        return bool(right) and (right[0].islower() or right[0] in ",;)]0123456789")

    if _EN_ORG_ABBREV_RE.search(s):
        first_word_m = re.match(r'^["\'“‘(\[]*([A-Za-z]+)', right)
        if not first_word_m:
            return True
        return first_word_m.group(1).lower() not in _EN_SENTENCE_STARTERS

    if _EN_SINGLE_INITIAL_RE.search(s):
        return True

    m = re.search(r"([A-Za-z]+)\.$", s)
    if not m:
        return False
    word = m.group(1).lower()
    if word in _EN_ABBREV_ALWAYS:
        return True
    if word in _EN_ABBREV_MAY_END:
        return bool(right) and (right[0].islower() or right[0] in ",;)]")
    return False


def _is_valid_boundary(text: str, match: re.Match[str], lang_code: str) -> bool:
    punct = match.group("punct")
    close = match.group("close") or ""
    fn = match.group("fn") or ""
    end_idx = match.end("fn") if fn else match.end("close")

    left = text[:end_idx].strip()
    right = text[match.end() :].strip()
    if len(left) < 2 or len(right) < 2:
        return False

    # Reject decimals / version numbers like 3.14 or 2.0 (digit immediately before '.' followed by digits)
    if punct == "." and fn and match.start() > 0 and text[match.start() - 1].isdigit():
        return False

    # Reject numbered section prefixes at start of paragraph (e.g., "1. Men and Women", "II. Crete")
    if punct == "." and len(left) <= 8 and _LEADING_INDEX_RE.match(left):
        return False

    # Protect short inline parentheticals like "(cf. Evans, p. 12. Vol. 2)" without locking whole quotes
    if left.count("(") > left.count(")"):
        last_open = left.rfind("(")
        if (len(left) - last_open) < 140:
            return False

    # Handle ellipses conservatively
    if punct in ("...", "…"):
        stripped_r = right.lstrip('"\'“‘«»([ ')
        if not stripped_r:
            return False
        if lang_code == "fa":
            return len(left) >= 25 and len(right) >= 12
        return stripped_r[0].isupper()

    # Check abbreviations on the text before optional footnote digits
    left_no_fn = text[: match.end("close")].strip()
    if punct == "." and _ends_with_abbreviation(left_no_fn, right, lang_code):
        return False

    stripped_right = right.lstrip('"\'“‘«»([ ')
    if not stripped_right:
        return False
    first_ch = stripped_right[0]

    if lang_code == "fa":
        # Keep Persian dialogue attribution attached after ?/! inside quotes
        if punct in ("!", "?", "؟") and close:
            if any(right.startswith(v) for v in _FA_DIALOGUE_VERBS):
                return False
        # Do not split if next token is a closing punctuation or stray comma
        if first_ch in ",،؛;:!؟?.)]»":
            return False
        return ("\u0600" <= first_ch <= "\u06ff") or first_ch.isdigit() or first_ch.isupper()

    # English / Latin: keep dialogue attribution ('"Wait!" he said.') attached on lowercase start
    if punct in ("!", "?") and close and right[0].islower():
        return False

    # Require uppercase letter or digit to start a new Latin-script sentence
    return first_ch.isupper() or first_ch.isdigit()


def segment_paragraph_rules(paragraph: str, lang_code: str = "en") -> list[str]:
    """Deterministically segment one edited-book paragraph using punctuation, quote, and abbreviation rules."""
    text = paragraph.strip()
    if not text:
        return []

    sentences: list[str] = []
    cursor = 0

    for match in _SPLIT_CANDIDATE_RE.finditer(text):
        rel_start = match.start() - cursor
        if rel_start < 0:
            continue
        rel_text = text[cursor:]
        rel_match = _SPLIT_CANDIDATE_RE.match(rel_text, rel_start)
        if rel_match and _is_valid_boundary(rel_text, rel_match, lang_code):
            end_pos = match.end("fn") if match.group("fn") else match.end("close")
            piece = text[cursor:end_pos].strip()
            if piece:
                sentences.append(piece)
            cursor = match.end()

    tail = text[cursor:].strip()
    if tail:
        sentences.append(tail)

    return sentences


def _invoke_neural_splitter(
    splitter: SentenceSplitterProtocol,
    texts: list[str],
) -> list[list[str]]:
    desired_kwargs = {
        "weighting": "hat",
        "split_on_input_newlines": False,
        "strip_whitespace": True,
    }
    accepted: dict[str, object] = {}
    try:
        params = inspect.signature(splitter.split).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        for k, v in desired_kwargs.items():
            if has_var_kw or k in params:
                accepted[k] = v
    except (TypeError, ValueError):
        accepted = {}

    raw = splitter.split(texts, **accepted)
    return [[s.strip() for s in batch if s and s.strip()] for batch in raw]


def _stitch_neural_false_splits(sents: list[str], lang_code: str) -> list[str]:
    """Repair obvious mid-sentence false splits when using an optional neural SaT model."""
    if len(sents) <= 1:
        return sents

    stitched: list[str] = [sents[0]]
    for curr in sents[1:]:
        prev = stitched[-1]
        if _PURE_PUNCT_RE.match(curr) or _ORPHAN_START_PUNCT_RE.match(curr):
            stitched[-1] = f"{prev}{curr}" if curr[0] in '."”’»«)],;:!?؟' else f"{prev} {curr}"
            continue
        if _ends_with_abbreviation(prev, curr, lang_code):
            stitched[-1] = f"{prev} {curr}"
            continue
        if not _TERMINAL_END_RE.search(prev):
            is_heading = _SHORT_HEADING_RE.match(prev) is not None or (
                len(prev) < 60 and (prev.endswith(":") or prev.isupper())
            )
            if not is_heading:
                stitched[-1] = f"{prev} {curr}"
                continue
        stitched.append(curr)
    return stitched


def segment_paragraphs(
    paragraphs: list[str],
    model_name: str = settings.default_sat_model,
    lang: str = "en",
    segmenter: SentenceSplitterProtocol | None = None,
) -> list[str]:
    """Split paragraphs into exact sentence spans using deterministic book rules or optional SaT."""
    non_empty = [p.strip() for p in paragraphs if p and p.strip()]
    if not non_empty:
        return []

    lang_code = (lang or "en").lower().split("-")[0]

    # Fast, deterministic punctuation-first engine (default for edited books)
    if segmenter is None and model_name == "rules":
        sentences: list[str] = []
        for para in non_empty:
            sentences.extend(segment_paragraph_rules(para, lang_code=lang_code))
        return sentences

    # Optional neural SaT path (or injected test stub)
    splitter = segmenter or get_segmenter(model_name)
    raw_batches = _invoke_neural_splitter(splitter, non_empty)

    sentences = []
    for para_sents in raw_batches:
        if not para_sents:
            continue
        cleaned = _stitch_neural_false_splits(para_sents, lang_code)
        for sent in cleaned:
            sentences.extend(segment_paragraph_rules(sent, lang_code=lang_code))
    return sentences


def segment_chapter(
    chapter: ChapterInput,
    model_name: str = settings.default_sat_model,
    cache: DiskCache | None = None,
    use_cache: bool = True,
    segmenter: SentenceSplitterProtocol | None = None,
) -> list[str]:
    """Segment a ChapterInput into ordered sentences with SHA-256 disk caching."""
    cache_key = DiskCache.make_key(
        chapter.sha256,
        model_name,
        chapter.lang,
        SEGMENT_CACHE_VERSION,
    )

    if cache is not None and use_cache:
        cached = cache.get_json("segments", cache_key)
        if isinstance(cached, list):
            return [str(s) for s in cached]

    sentences = segment_paragraphs(
        chapter.paragraphs,
        model_name=model_name,
        lang=chapter.lang,
        segmenter=segmenter,
    )

    if cache is not None and use_cache:
        cache.set_json("segments", cache_key, sentences)

    return sentences