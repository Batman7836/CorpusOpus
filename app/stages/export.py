from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
from lxml import etree

from app.models import AlignedPair, ExportFormat, PairStatus

XML_LANG_ATTR = "{http://www.w3.org/XML/1998/namespace}lang"
_INVALID_XML_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")

_TSV_COLUMNS = [
    "id",
    "chapter_index",
    "chapter_label",
    "src_text",
    "tgt_text",
    "alignment_type",
    "similarity",
    "length_ratio",
    "status",
    "edited",
]


def _sanitize_xml_text(text: str) -> str:
    return _INVALID_XML_CHAR_RE.sub("", text or "")


def _clean_tsv_cell(text: str) -> str:
    return re.sub(r"[\t\r\n]+", " ", text or "").strip()


def filter_export_pairs(
    pairs: Iterable[AlignedPair],
    statuses: set[PairStatus] | None = None,
    require_both_sides: bool = True,
) -> list[AlignedPair]:
    allowed = statuses if statuses is not None else {PairStatus.ACCEPTED}
    selected: list[AlignedPair] = []
    for pair in pairs:
        if pair.status not in allowed:
            continue
        if require_both_sides and (not pair.src_text.strip() or not pair.tgt_text.strip()):
            continue
        selected.append(pair)
    return selected


def _atomic_write_bytes(target: Path, payload: bytes) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, target)
    return target


def build_tmx_bytes(
    pairs: list[AlignedPair],
    *,
    src_lang: str,
    tgt_lang: str,
    tool_name: str = "CorpusBuilder",
    tool_version: str = "2.0.0",
) -> bytes:
    """Serialize combined multi-chapter pairs to valid UTF-8 TMX 1.4b XML."""
    now_tmx = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    tmx = etree.Element("tmx", version="1.4")
    etree.SubElement(
        tmx,
        "header",
        creationtool=tool_name,
        creationtoolversion=tool_version,
        datatype="PlainText",
        segtype="sentence",
        adminlang="en-US",
        srclang=src_lang,
        creationdate=now_tmx,
        **{"o-tmf": tool_name},
    )
    body = etree.SubElement(tmx, "body")

    for pair in pairs:
        src_clean = _sanitize_xml_text(pair.src_text).strip()
        tgt_clean = _sanitize_xml_text(pair.tgt_text).strip()
        if not src_clean or not tgt_clean:
            continue

        tu = etree.SubElement(body, "tu", tuid=pair.id, creationdate=now_tmx)

        if pair.chapter_label:
            prop_ch = etree.SubElement(tu, "prop", type="x-chapter")
            prop_ch.text = _sanitize_xml_text(pair.chapter_label)

        prop_sim = etree.SubElement(tu, "prop", type="x-similarity")
        prop_sim.text = f"{pair.similarity:.4f}"

        prop_align = etree.SubElement(tu, "prop", type="x-alignment-type")
        prop_align.text = pair.alignment_type

        tuv_src = etree.SubElement(tu, "tuv")
        tuv_src.set(XML_LANG_ATTR, src_lang)
        seg_src = etree.SubElement(tuv_src, "seg")
        seg_src.text = src_clean

        tuv_tgt = etree.SubElement(tu, "tuv")
        tuv_tgt.set(XML_LANG_ATTR, tgt_lang)
        seg_tgt = etree.SubElement(tuv_tgt, "seg")
        seg_tgt.text = tgt_clean

    return etree.tostring(
        tmx,
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=True,
        doctype='<!DOCTYPE tmx SYSTEM "tmx14.dtd">',
    )


def export_tmx(
    pairs: list[AlignedPair],
    output_path: Path,
    *,
    src_lang: str,
    tgt_lang: str,
) -> Path:
    return _atomic_write_bytes(
        output_path,
        build_tmx_bytes(pairs, src_lang=src_lang, tgt_lang=tgt_lang),
    )


def export_jsonl(
    pairs: list[AlignedPair],
    output_path: Path,
    *,
    src_lang: str,
    tgt_lang: str,
) -> Path:
    lines = [
        json.dumps(
            {
                "id": p.id,
                "chapter_index": p.chapter_index,
                "chapter_label": p.chapter_label,
                "src_lang": src_lang,
                "tgt_lang": tgt_lang,
                "src_text": p.src_text,
                "tgt_text": p.tgt_text,
                "alignment_type": p.alignment_type,
                "similarity": p.similarity,
                "length_ratio": p.length_ratio,
                "status": p.status.value,
                "edited": p.edited,
            },
            ensure_ascii=False,
        )
        for p in pairs
    ]
    content = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    return _atomic_write_bytes(output_path, content)


def export_tsv(pairs: list[AlignedPair], output_path: Path) -> Path:
    rows = ["\t".join(_TSV_COLUMNS)]
    for p in pairs:
        rows.append(
            "\t".join(
                [
                    p.id,
                    str(p.chapter_index),
                    _clean_tsv_cell(p.chapter_label),
                    _clean_tsv_cell(p.src_text),
                    _clean_tsv_cell(p.tgt_text),
                    p.alignment_type,
                    f"{p.similarity:.4f}",
                    f"{p.length_ratio:.4f}",
                    p.status.value,
                    str(p.edited).lower(),
                ]
            )
        )
    content = ("\n".join(rows) + "\n").encode("utf-8")
    return _atomic_write_bytes(output_path, content)


def export_parquet(
    pairs: list[AlignedPair],
    output_path: Path,
    *,
    src_lang: str,
    tgt_lang: str,
) -> Path:
    records = [
        {
            "id": p.id,
            "chapter_index": int(p.chapter_index),
            "chapter_label": p.chapter_label,
            "src_lang": src_lang,
            "tgt_lang": tgt_lang,
            "src_text": p.src_text,
            "tgt_text": p.tgt_text,
            "alignment_type": p.alignment_type,
            "similarity": float(p.similarity),
            "length_ratio": float(p.length_ratio),
            "status": p.status.value,
            "edited": bool(p.edited),
        }
        for p in pairs
    ]

    if records:
        df = pd.DataFrame(records)
        df["chapter_index"] = df["chapter_index"].astype("int32")
    else:
        df = pd.DataFrame(
            {
                "id": pd.Series(dtype="string"),
                "chapter_index": pd.Series(dtype="int32"),
                "chapter_label": pd.Series(dtype="string"),
                "src_lang": pd.Series(dtype="string"),
                "tgt_lang": pd.Series(dtype="string"),
                "src_text": pd.Series(dtype="string"),
                "tgt_text": pd.Series(dtype="string"),
                "alignment_type": pd.Series(dtype="string"),
                "similarity": pd.Series(dtype="float64"),
                "length_ratio": pd.Series(dtype="float64"),
                "status": pd.Series(dtype="string"),
                "edited": pd.Series(dtype="bool"),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    df.to_parquet(tmp, index=False, engine="pyarrow")
    os.replace(tmp, output_path)
    return output_path


def export_corpus(
    pairs: Iterable[AlignedPair],
    output_path: Path,
    fmt: ExportFormat,
    *,
    src_lang: str,
    tgt_lang: str,
    statuses: set[PairStatus] | None = None,
) -> Path:
    require_both = fmt == ExportFormat.TMX or statuses is None
    selected = filter_export_pairs(
        pairs,
        statuses=statuses,
        require_both_sides=require_both,
    )

    if fmt == ExportFormat.TMX:
        return export_tmx(selected, output_path, src_lang=src_lang, tgt_lang=tgt_lang)
    if fmt == ExportFormat.JSONL:
        return export_jsonl(selected, output_path, src_lang=src_lang, tgt_lang=tgt_lang)
    if fmt == ExportFormat.TSV:
        return export_tsv(selected, output_path)
    if fmt == ExportFormat.PARQUET:
        return export_parquet(selected, output_path, src_lang=src_lang, tgt_lang=tgt_lang)

    raise ValueError(f"Unsupported export format: {fmt}")