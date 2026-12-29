from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from lxml import etree

from app.models import ExportFormat, JobConfig, PairStatus
from app.stages.align import RawAlignment
from app.stages.export import XML_LANG_ATTR, export_corpus
from app.stages.load import discover_chapter_files, pair_chapter_files
from app.stages.score import compute_summary, rescore_pair, score_and_triage


def _sample_raw_alignments() -> list[RawAlignment]:
    return [
        RawAlignment(
            src_text='Crete & Knossos: "a fair land" <ancient>\x07.',
            tgt_text="کرت و کنوسوس: سرزمینی پرمایه و می‌درخشد.",
            alignment_type="1:1",
            similarity=0.88,
        ),
        RawAlignment(
            src_text="Short.",
            tgt_text="این جمله ترجمه‌ای بسیار طولانی‌تر از متن اصلی دارد و باید بازبینی شود.",
            alignment_type="1:2",
            similarity=0.81,
        ),
        RawAlignment(
            src_text="The harbor lay quiet at dawn.",
            tgt_text="بندرگاه در سپیده‌دم آرام بود.",
            alignment_type="1:1",
            similarity=0.61,
        ),
        RawAlignment(
            src_text="Unrelated source line.",
            tgt_text="جمله کاملاً بی‌ربط در زبان هدف.",
            alignment_type="1:1",
            similarity=0.32,
        ),
        RawAlignment(
            src_text="Orphan sentence left over.",
            tgt_text="",
            alignment_type="1:0",
            similarity=0.0,
        ),
    ]


def test_score_triage_and_summary() -> None:
    cfg = JobConfig(
        src_lang="en",
        tgt_lang="fa",
        accept_threshold=0.72,
        review_threshold=0.50,
        min_length_ratio=0.35,
        max_length_ratio=2.80,
    )
    pairs = score_and_triage(_sample_raw_alignments(), cfg)

    assert [p.id for p in pairs] == ["p_00001", "p_00002", "p_00003", "p_00004", "p_00005"]
    assert [p.status for p in pairs] == [
        PairStatus.ACCEPTED,
        PairStatus.REVIEW,
        PairStatus.REVIEW,
        PairStatus.DROPPED,
        PairStatus.DROPPED,
    ]
    assert pairs[4].length_ratio == 0.0

    summary = compute_summary(pairs, chapters_processed=1, src_sentences=5, tgt_sentences=5)
    assert summary.chapters_processed == 1
    assert summary.total_pairs == 5
    assert summary.accepted == 1
    assert summary.review == 2
    assert summary.dropped == 2
    assert summary.avg_similarity == 0.655


def test_rescore_pair_updates_ratio_and_status() -> None:
    cfg = JobConfig()
    pairs = score_and_triage(_sample_raw_alignments(), cfg)
    borderline = pairs[2]
    assert borderline.status == PairStatus.REVIEW

    approved = rescore_pair(borderline, cfg, explicit_status=PairStatus.ACCEPTED)
    assert approved.status == PairStatus.ACCEPTED
    assert approved.edited is True

    improved = rescore_pair(
        borderline,
        cfg,
        src_text="The harbor was quiet at dawn.",
        tgt_text="بندرگاه هنگام سپیده‌دم آرام بود.",
        similarity=0.86,
    )
    assert improved.status == PairStatus.ACCEPTED
    assert improved.edited is True


def test_export_tmx_valid_xml_and_cat_tool_metadata(tmp_path: Path) -> None:
    cfg = JobConfig(src_lang="en", tgt_lang="fa")
    pairs = score_and_triage(_sample_raw_alignments(), cfg)

    tmx_path = export_corpus(
        pairs,
        tmp_path / "corpus.tmx",
        ExportFormat.TMX,
        src_lang="en",
        tgt_lang="fa",
    )
    raw_xml = tmx_path.read_bytes()
    assert b'<!DOCTYPE tmx SYSTEM "tmx14.dtd">' in raw_xml

    root = etree.fromstring(raw_xml)
    assert root.tag == "tmx"
    assert root.attrib["version"] == "1.4"

    tus = root.findall("./body/tu")
    assert len(tus) == 1
    tu = tus[0]
    assert tu.attrib["tuid"] == "p_00001"

    props = {p.attrib["type"]: p.text for p in tu.findall("prop")}
    assert props["x-similarity"] == "0.8800"
    assert props["x-alignment-type"] == "1:1"

    tuvs = tu.findall("tuv")
    assert tuvs[0].attrib[XML_LANG_ATTR] == "en"
    assert tuvs[1].attrib[XML_LANG_ATTR] == "fa"
    assert tuvs[0].findtext("seg") == 'Crete & Knossos: "a fair land" <ancient>.'
    assert "\u200c" in (tuvs[1].findtext("seg") or "")


def test_export_jsonl_tsv_and_parquet_roundtrip(tmp_path: Path) -> None:
    cfg = JobConfig(src_lang="en", tgt_lang="fa")
    pairs = score_and_triage(_sample_raw_alignments(), cfg)
    pairs[0] = rescore_pair(
        pairs[0],
        cfg,
        src_text="Line one\twith tab\nand newline.",
        explicit_status=PairStatus.ACCEPTED,
    )

    jsonl_path = export_corpus(
        pairs,
        tmp_path / "corpus.jsonl",
        ExportFormat.JSONL,
        src_lang="en",
        tgt_lang="fa",
        statuses={PairStatus.ACCEPTED, PairStatus.REVIEW},
    )
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert rows[0]["src_lang"] == "en"
    assert "\u200c" in rows[0]["tgt_text"]

    tsv_path = export_corpus(
        pairs,
        tmp_path / "corpus.tsv",
        ExportFormat.TSV,
        src_lang="en",
        tgt_lang="fa",
    )
    tsv_lines = tsv_path.read_text(encoding="utf-8").splitlines()
    assert len(tsv_lines) == 2
    cols = tsv_lines[1].split("\t")
    assert len(cols) == 10
    assert cols[3] == "Line one with tab and newline."

    pq_path = export_corpus(
        pairs,
        tmp_path / "corpus.parquet",
        ExportFormat.PARQUET,
        src_lang="en",
        tgt_lang="fa",
    )
    df = pd.read_parquet(pq_path)
    assert len(df) == 1
    assert df.loc[0, "id"] == "p_00001"
    assert df.loc[0, "status"] == "accepted"

    empty_pq = export_corpus(
        [],
        tmp_path / "empty.parquet",
        ExportFormat.PARQUET,
        src_lang="en",
        tgt_lang="fa",
    )
    empty_df = pd.read_parquet(empty_pq)
    assert len(empty_df) == 0
    assert list(empty_df.columns) == [
        "id",
        "chapter_index",
        "chapter_label",
        "src_lang",
        "tgt_lang",
        "src_text",
        "tgt_text",
        "alignment_type",
        "similarity",
        "length_ratio",
        "status",
        "edited",
    ]


def test_folder_discovery_natural_order_and_chapter_pairing(tmp_path: Path) -> None:
    src_dir = tmp_path / "en_chapters"
    tgt_dir = tmp_path / "fa_chapters"
    src_dir.mkdir()
    tgt_dir.mkdir()

    for name in ("ch01_en.txt", "ch2_en.txt", "ch10_en.txt", "03_Crete.txt", "appendix_en.txt"):
        (src_dir / name).write_text("English text.", encoding="utf-8")

    for name in ("ch01_fa.txt", "ch02_fa.txt", "ch10_fa.txt", "03_کرت.txt", "preface_fa.txt"):
        (tgt_dir / name).write_text("متن فارسی.", encoding="utf-8")

    result = pair_chapter_files(
        discover_chapter_files(src_dir),
        discover_chapter_files(tgt_dir),
        src_lang="en",
        tgt_lang="fa",
    )

    assert [(p.src_filename, p.tgt_filename) for p in result.pairs] == [
        ("03_Crete.txt", "03_کرت.txt"),
        ("ch01_en.txt", "ch01_fa.txt"),
        ("ch2_en.txt", "ch02_fa.txt"),
        ("ch10_en.txt", "ch10_fa.txt"),
    ]
    assert result.unmatched_src == ["appendix_en.txt"]
    assert result.unmatched_tgt == ["preface_fa.txt"]


def test_combined_multi_chapter_tmx_and_parquet_export(tmp_path: Path) -> None:
    cfg = JobConfig(src_lang="en", tgt_lang="fa")

    ch1_pairs = score_and_triage(
        [RawAlignment("Dawn broke over Crete.", "سپیده بر کرت دمید.", "1:1", 0.91)],
        cfg,
        chapter_index=0,
        chapter_label="ch01",
    )
    ch2_pairs = score_and_triage(
        [RawAlignment("The ships sailed north.", "کشتی‌ها به سوی شمال رفتند.", "1:1", 0.89)],
        cfg,
        chapter_index=1,
        chapter_label="ch02",
    )
    combined = ch1_pairs + ch2_pairs

    summary = compute_summary(combined, chapters_processed=2, src_sentences=2, tgt_sentences=2)
    assert summary.chapters_processed == 2
    assert summary.accepted == 2

    tmx_path = export_corpus(
        combined, tmp_path / "book_combined.tmx", ExportFormat.TMX, src_lang="en", tgt_lang="fa"
    )
    root = etree.fromstring(tmx_path.read_bytes())
    tus = root.findall("./body/tu")
    assert [tu.attrib["tuid"] for tu in tus] == ["ch01_p_00001", "ch02_p_00001"]
    assert [tu.find("./prop[@type='x-chapter']").text for tu in tus] == ["ch01", "ch02"]

    pq_path = export_corpus(
        combined,
        tmp_path / "book_combined.parquet",
        ExportFormat.PARQUET,
        src_lang="en",
        tgt_lang="fa",
    )
    df = pd.read_parquet(pq_path)
    assert list(df["chapter_label"]) == ["ch01", "ch02"]
    assert list(df["chapter_index"]) == [0, 1]