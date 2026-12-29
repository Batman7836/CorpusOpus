from __future__ import annotations

import csv
import io
import json
import random
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from xml.sax.saxutils import escape as xml_escape

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.models import AlignedPair, JobRecord, PairStatus

router = APIRouter(prefix="/api/corpus", tags=["corpus"])

_XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_SLUG_RE = re.compile(r"[^a-zA-Z0-9_\-]+")

ExportFormat = Literal[
    "mizan_bundle",
    "moses_zip",
    "tmx",
    "parquet",
    "jsonl",
    "tsv",
]


class GeneralCorpusExportRequest(BaseModel):
    job_ids: list[str] = Field(..., min_length=1)
    corpus_name: str = Field(default="general_corpus", min_length=1, max_length=80)
    fmt: ExportFormat = "mizan_bundle"
    include_review: bool = False
    deduplicate: bool = True
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    include_splits: bool = False
    split_seed: int = 42


@dataclass(frozen=True)
class CorpusEntry:
    corpus_id: str
    job_id: str
    source_book: str
    chapter_label: str
    src_text: str
    tgt_text: str
    alignment_type: str
    similarity: float
    length_ratio: float
    status: str


def _slugify(name: str) -> str:
    cleaned = _SLUG_RE.sub("_", name.strip()).strip("_-").lower()
    return cleaned or "general_corpus"


def _clean_single_line(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\r", " ").replace("\n", " ").replace("\t", " ")).strip()


def _xml_safe(text: str) -> str:
    return xml_escape(_XML_ILLEGAL_RE.sub("", text))


def _flip_alignment_type(alignment_type: str) -> str:
    if ":" not in alignment_type:
        return alignment_type
    left, right = alignment_type.split(":", 1)
    return f"{right}:{left}"


def _load_job_and_pairs(job_id: str) -> tuple[JobRecord, list[AlignedPair]]:
    job_dir = settings.jobs_dir / job_id
    meta_path = job_dir / "job.json"
    pairs_path = job_dir / "pairs.json"

    if not meta_path.exists() or not pairs_path.exists():
        raise HTTPException(status_code=404, detail=f"Completed job '{job_id}' not found on disk.")

    job = JobRecord.model_validate_json(meta_path.read_text(encoding="utf-8"))
    if job.progress.stage != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Job '{job_id}' ({job.job_label}) is '{job.progress.stage}', not completed.",
        )

    raw_pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    pairs = [AlignedPair.model_validate(item) for item in raw_pairs]
    return job, pairs


def _collect_entries(
    req: GeneralCorpusExportRequest,
) -> tuple[str, str, list[CorpusEntry], list[dict[str, object]], int]:
    """Merge, direction-align, filter, and optionally deduplicate pairs across selected jobs."""
    seen_job_ids: list[str] = []
    for jid in req.job_ids:
        if jid not in seen_job_ids:
            seen_job_ids.append(jid)

    canonical_src: str | None = None
    canonical_tgt: str | None = None
    entries: list[CorpusEntry] = []
    job_stats: list[dict[str, object]] = []
    seen_pairs: set[tuple[str, str]] = set()
    duplicates_removed = 0
    counter = 0

    for jid in seen_job_ids:
        job, pairs = _load_job_and_pairs(jid)
        j_src = job.config.src_lang.lower()
        j_tgt = job.config.tgt_lang.lower()

        if canonical_src is None:
            canonical_src, canonical_tgt = j_src, j_tgt
            flip = False
        elif (j_src, j_tgt) == (canonical_src, canonical_tgt):
            flip = False
        elif (j_src, j_tgt) == (canonical_tgt, canonical_src):
            flip = True
        else:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Language mismatch: job '{job.job_label}' ({j_src}->{j_tgt}) "
                    f"does not match ({canonical_src}->{canonical_tgt})."
                ),
            )

        kept_for_job = 0
        dupes_for_job = 0

        for p in pairs:
            if p.status == PairStatus.DROPPED or p.alignment_type in ("1:0", "0:1"):
                continue

            if req.min_similarity is not None:
                # Allow both accepted and review pairs that meet the explicit similarity floor
                if p.similarity < req.min_similarity and not (
                    p.edited and p.status == PairStatus.ACCEPTED
                ):
                    continue
            else:
                if p.status == PairStatus.REVIEW and not req.include_review:
                    continue

            src_raw = p.tgt_text if flip else p.src_text
            tgt_raw = p.src_text if flip else p.tgt_text
            src_clean = _clean_single_line(src_raw)
            tgt_clean = _clean_single_line(tgt_raw)
            if not src_clean or not tgt_clean:
                continue

            if req.deduplicate:
                key = (src_clean, tgt_clean)
                if key in seen_pairs:
                    duplicates_removed += 1
                    dupes_for_job += 1
                    continue
                seen_pairs.add(key)

            counter += 1
            ratio = round(len(src_clean) / len(tgt_clean), 4)
            atype = _flip_alignment_type(p.alignment_type) if flip else p.alignment_type

            entries.append(
                CorpusEntry(
                    corpus_id=f"c_{counter:07d}",
                    job_id=job.job_id,
                    source_book=job.job_label,
                    chapter_label=p.chapter_label or f"ch{p.chapter_index + 1:02d}",
                    src_text=src_clean,
                    tgt_text=tgt_clean,
                    alignment_type=atype,
                    similarity=round(float(p.similarity), 4),
                    length_ratio=ratio,
                    status=p.status.value,
                )
            )
            kept_for_job += 1

        job_stats.append(
            {
                "job_id": job.job_id,
                "label": job.job_label,
                "chapters": len(job.chapter_pairs),
                "direction_flipped": flip,
                "pairs_contributed": kept_for_job,
                "duplicates_skipped": dupes_for_job,
            }
        )

    if not entries or canonical_src is None or canonical_tgt is None:
        raise HTTPException(
            status_code=400,
            detail="No sentence pairs matched your export filters across the selected jobs.",
        )

    return canonical_src, canonical_tgt, entries, job_stats, duplicates_removed


def _build_moses_texts(entries: list[CorpusEntry]) -> tuple[bytes, bytes]:
    src_bytes = ("\n".join(e.src_text for e in entries) + "\n").encode("utf-8")
    tgt_bytes = ("\n".join(e.tgt_text for e in entries) + "\n").encode("utf-8")
    return src_bytes, tgt_bytes


def _build_tsv_bytes(entries: list[CorpusEntry], src_lang: str, tgt_lang: str) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "id",
            "source_book",
            "chapter",
            src_lang,
            tgt_lang,
            "similarity",
            "alignment_type",
            "length_ratio",
        ]
    )
    for e in entries:
        writer.writerow(
            [
                e.corpus_id,
                e.source_book,
                e.chapter_label,
                e.src_text,
                e.tgt_text,
                f"{e.similarity:.4f}",
                e.alignment_type,
                f"{e.length_ratio:.4f}",
            ]
        )
    return buf.getvalue().encode("utf-8")


def _build_jsonl_bytes(entries: list[CorpusEntry], src_lang: str, tgt_lang: str) -> bytes:
    lines: list[str] = []
    for e in entries:
        obj = {
            "id": e.corpus_id,
            "source_book": e.source_book,
            "chapter": e.chapter_label,
            "translation": {src_lang: e.src_text, tgt_lang: e.tgt_text},
            "similarity": e.similarity,
            "alignment_type": e.alignment_type,
        }
        lines.append(json.dumps(obj, ensure_ascii=False))
    return ("\n".join(lines) + "\n").encode("utf-8")


def _build_tmx_bytes(entries: list[CorpusEntry], src_lang: str, tgt_lang: str) -> bytes:
    now_iso = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<!DOCTYPE tmx SYSTEM "tmx14.dtd">',
        '<tmx version="1.4">',
        (
            f'  <header creationtool="CorpusBuilder" creationtoolversion="2.0" '
            f'segtype="sentence" o-tmf="unknown" adminlang="en" '
            f'srclang="{_xml_safe(src_lang)}" datatype="PlainText" creationdate="{now_iso}"/>'
        ),
        "  <body>",
    ]
    for e in entries:
        parts.append(f'    <tu tuid="{_xml_safe(e.corpus_id)}">')
        parts.append(f'      <prop type="x-source-book">{_xml_safe(e.source_book)}</prop>')
        parts.append(f'      <prop type="x-chapter">{_xml_safe(e.chapter_label)}</prop>')
        parts.append(f'      <prop type="x-similarity">{e.similarity:.4f}</prop>')
        parts.append(f'      <tuv xml:lang="{_xml_safe(src_lang)}"><seg>{_xml_safe(e.src_text)}</seg></tuv>')
        parts.append(f'      <tuv xml:lang="{_xml_safe(tgt_lang)}"><seg>{_xml_safe(e.tgt_text)}</seg></tuv>')
        parts.append("    </tu>")
    parts.append("  </body>")
    parts.append("</tmx>\n")
    return "\n".join(parts).encode("utf-8")


def _build_parquet_bytes(entries: list[CorpusEntry], src_lang: str, tgt_lang: str) -> bytes:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise HTTPException(
            status_code=500,
            detail="pyarrow is required for Parquet export. Install it with `pip install pyarrow`.",
        ) from exc

    table = pa.table(
        {
            "id": [e.corpus_id for e in entries],
            "source_book": [e.source_book for e in entries],
            "chapter": [e.chapter_label for e in entries],
            src_lang: [e.src_text for e in entries],
            tgt_lang: [e.tgt_text for e in entries],
            "similarity": [e.similarity for e in entries],
            "alignment_type": [e.alignment_type for e in entries],
            "length_ratio": [e.length_ratio for e in entries],
        }
    )
    buf = io.BytesIO()
    pq.write_table(table, buf, compression="snappy")
    return buf.getvalue()


def _split_entries(
    entries: list[CorpusEntry],
    seed: int = 42,
) -> dict[str, list[CorpusEntry]]:
    """Create deterministic train/valid/test splits suitable for NMT / LLM fine-tuning."""
    indices = list(range(len(entries)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n = len(entries)
    if n < 20:
        return {"train": [entries[i] for i in indices], "valid": [], "test": []}

    eval_size = min(2000, max(1, int(n * 0.02)))
    if eval_size * 2 >= n:
        eval_size = max(1, n // 10)

    test_idx = indices[:eval_size]
    valid_idx = indices[eval_size : eval_size * 2]
    train_idx = indices[eval_size * 2 :]

    return {
        "train": [entries[i] for i in train_idx],
        "valid": [entries[i] for i in valid_idx],
        "test": [entries[i] for i in test_idx],
    }


def _build_manifest_and_readme(
    slug: str,
    corpus_name: str,
    src_lang: str,
    tgt_lang: str,
    entries: list[CorpusEntry],
    job_stats: list[dict[str, object]],
    duplicates_removed: int,
    req: GeneralCorpusExportRequest,
    split_counts: dict[str, int] | None = None,
) -> tuple[bytes, bytes]:
    src_words = sum(len(e.src_text.split()) for e in entries)
    tgt_words = sum(len(e.tgt_text.split()) for e in entries)
    src_chars = sum(len(e.src_text) for e in entries)
    tgt_chars = sum(len(e.tgt_text) for e in entries)
    avg_sim = round(sum(e.similarity for e in entries) / len(entries), 4)
    created_utc = datetime.now(timezone.utc).isoformat()

    manifest = {
        "corpus_name": corpus_name,
        "slug": slug,
        "created_utc": created_utc,
        "languages": {"src": src_lang, "tgt": tgt_lang},
        "total_pairs": len(entries),
        "duplicates_removed": duplicates_removed,
        "avg_similarity": avg_sim,
        "stats": {
            f"{src_lang}_words": src_words,
            f"{tgt_lang}_words": tgt_words,
            f"{src_lang}_chars": src_chars,
            f"{tgt_lang}_chars": tgt_chars,
        },
        "filters": {
            "include_review": req.include_review,
            "deduplicate": req.deduplicate,
            "min_similarity": req.min_similarity,
        },
        "splits": split_counts,
        "sources": job_stats,
    }

    rows = [
        f"| {s['label']} | `{s['job_id']}` | {s['chapters']} | {s['pairs_contributed']:,} | {s['duplicates_skipped']:,} |"
        for s in job_stats
    ]
    split_section = ""
    if split_counts:
        split_section = (
            "\n## Splits (`splits/`)\n\n"
            f"- **Train:** {split_counts['train']:,} pairs\n"
            f"- **Validation:** {split_counts['valid']:,} pairs\n"
            f"- **Test:** {split_counts['test']:,} pairs\n"
            f"- **Random Seed:** `{req.split_seed}`\n"
        )

    readme = f"""# {corpus_name} ({src_lang.upper()}–{tgt_lang.upper()} Parallel Corpus)

Generated with **CorpusBuilder** on {created_utc}.

## Corpus Statistics

| Metric | Value |
| :--- | ---: |
| **Language Pair** | `{src_lang}` ↔ `{tgt_lang}` |
| **Total Aligned Pairs** | {len(entries):,} |
| **Duplicates Removed** | {duplicates_removed:,} |
| **Mean LaBSE Similarity** | {avg_sim:.4f} |
| **Source Words ({src_lang})** | {src_words:,} |
| **Target Words ({tgt_lang})** | {tgt_words:,} |
| **Source Characters ({src_lang})** | {src_chars:,} |
| **Target Characters ({tgt_lang})** | {tgt_chars:,} |

## Included Files

- `{slug}.{src_lang}` & `{slug}.{tgt_lang}` — Line-aligned UTF-8 Moses bitext (1 sentence pair per line, Mizan/OPUS style).
- `{slug}.tmx` — TMX 1.4b Translation Memory for Trados Studio / memoQ.
- `{slug}.parquet` — Columnar dataset ready for Hugging Face `datasets`, Pandas, or DuckDB.
- `{slug}.jsonl` — Line-delimited JSON with `translation` dict for NMT / LLM fine-tuning.
- `{slug}.tsv` — Tab-separated table with book, chapter, and similarity metadata.
- `manifest.json` — Machine-readable corpus provenance and statistics.
{split_section}
## Source Books / Jobs

| Book / Job | Job ID | Chapters | Pairs Included | Duplicates Skipped |
| :--- | :--- | ---: | ---: | ---: |
{chr(10).join(rows)}
"""

    return (
        json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
        readme.encode("utf-8"),
    )


@router.post("/export")
def export_general_corpus(req: GeneralCorpusExportRequest) -> FileResponse:
    """Merge multiple completed jobs into a unified Mizan-style parallel corpus download."""
    src_lang, tgt_lang, entries, job_stats, duplicates_removed = _collect_entries(req)

    slug = _slugify(req.corpus_name)
    out_dir = settings.output_dir / "corpora"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    headers = {
        "X-Corpus-Pairs": str(len(entries)),
        "X-Corpus-Jobs": str(len(job_stats)),
        "X-Corpus-Duplicates-Removed": str(duplicates_removed),
        "Access-Control-Expose-Headers": (
            "Content-Disposition, X-Corpus-Pairs, X-Corpus-Jobs, X-Corpus-Duplicates-Removed"
        ),
    }

    if req.fmt == "tsv":
        out_path = out_dir / f"{slug}_{src_lang}-{tgt_lang}_{ts}.tsv"
        out_path.write_bytes(_build_tsv_bytes(entries, src_lang, tgt_lang))
        return FileResponse(out_path, filename=out_path.name, media_type="text/tab-separated-values", headers=headers)

    if req.fmt == "jsonl":
        out_path = out_dir / f"{slug}_{src_lang}-{tgt_lang}_{ts}.jsonl"
        out_path.write_bytes(_build_jsonl_bytes(entries, src_lang, tgt_lang))
        return FileResponse(out_path, filename=out_path.name, media_type="application/x-ndjson", headers=headers)

    if req.fmt == "tmx":
        out_path = out_dir / f"{slug}_{src_lang}-{tgt_lang}_{ts}.tmx"
        out_path.write_bytes(_build_tmx_bytes(entries, src_lang, tgt_lang))
        return FileResponse(out_path, filename=out_path.name, media_type="application/xml", headers=headers)

    if req.fmt == "parquet":
        out_path = out_dir / f"{slug}_{src_lang}-{tgt_lang}_{ts}.parquet"
        out_path.write_bytes(_build_parquet_bytes(entries, src_lang, tgt_lang))
        return FileResponse(out_path, filename=out_path.name, media_type="application/octet-stream", headers=headers)

    # ZIP archives: either lightweight Moses bitext or full Mizan release bundle
    suffix = "mizan_bundle" if req.fmt == "mizan_bundle" else "moses_bitext"
    out_path = out_dir / f"{slug}_{src_lang}-{tgt_lang}_{suffix}_{ts}.zip"
    src_bytes, tgt_bytes = _build_moses_texts(entries)

    split_data = _split_entries(entries, seed=req.split_seed) if req.include_splits else None
    split_counts = {k: len(v) for k, v in split_data.items()} if split_data else None
    manifest_bytes, readme_bytes = _build_manifest_and_readme(
        slug=slug,
        corpus_name=req.corpus_name.strip(),
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        entries=entries,
        job_stats=job_stats,
        duplicates_removed=duplicates_removed,
        req=req,
        split_counts=split_counts,
    )

    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{slug}.{src_lang}", src_bytes)
        zf.writestr(f"{slug}.{tgt_lang}", tgt_bytes)
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr("README.md", readme_bytes)

        if req.fmt == "mizan_bundle":
            zf.writestr(f"{slug}.tsv", _build_tsv_bytes(entries, src_lang, tgt_lang))
            zf.writestr(f"{slug}.jsonl", _build_jsonl_bytes(entries, src_lang, tgt_lang))
            zf.writestr(f"{slug}.tmx", _build_tmx_bytes(entries, src_lang, tgt_lang))
            try:
                zf.writestr(f"{slug}.parquet", _build_parquet_bytes(entries, src_lang, tgt_lang))
            except HTTPException:
                pass

        if split_data:
            for split_name, split_rows in split_data.items():
                if not split_rows:
                    continue
                s_b, t_b = _build_moses_texts(split_rows)
                zf.writestr(f"splits/{split_name}.{src_lang}", s_b)
                zf.writestr(f"splits/{split_name}.{tgt_lang}", t_b)

    return FileResponse(out_path, filename=out_path.name, media_type="application/zip", headers=headers)