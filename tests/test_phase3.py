from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from app.cache import DiskCache
from app.models import ChapterInput
from app.stages.align import (
    RawAlignment,
    align_sentences,
    compute_pair_similarity,
)
from app.stages.segment import segment_chapter


class FakeSemanticEmbedder:
    """Deterministic compositional embedder for fast offline DP testing.

    Maps concept tags like [C1], [C2] to orthogonal basis vectors so merged
    windows (e.g. '[C1]' + '[C2]') match a single combined sentence '[C1] [C2]'
    with cosine similarity 1.0, while partial matches score ~0.707.
    """

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim
        self.encode_calls = 0

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 64,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.encode_calls += 1
        out = np.zeros((len(sentences), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(sentences):
            tags = re.findall(r"\[([A-Z0-9_]+)\]", text)
            for tag in tags:
                slot = abs(hash(tag)) % self.dim
                # Use stable deterministic hashing per tag name
                slot = sum((i + 1) * ord(ch) for i, ch in enumerate(tag)) % self.dim
                out[row_idx, slot] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            out = out / norms
        return out


class FakeSegmenter:
    def __init__(self) -> None:
        self.calls = 0

    def split(self, texts: list[str]) -> list[list[str]]:
        self.calls += 1
        return [[s.strip() for s in re.split(r"(?<=[.!?؟])\s+", t) if s.strip()] for t in texts]


def test_segment_chapter_preserves_order_and_caches(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cache")
    stub = FakeSegmenter()
    chapter = ChapterInput(
        filename="ch1.txt",
        sha256="sha-ch1",
        lang="fa",
        paragraphs=["باران بارید. هوا سرد شد.", "آفتاب طلوع کرد؟ بله!"],
        text="باران بارید. هوا سرد شد.\n\nآفتاب طلوع کرد؟ بله!",
    )

    sents_1 = segment_chapter(chapter, model_name="sat-3l-sm", cache=cache, segmenter=stub)
    assert sents_1 == ["باران بارید.", "هوا سرد شد.", "آفتاب طلوع کرد؟", "بله!"]
    assert stub.calls == 1

    # Second call should hit disk cache without invoking the segmenter again
    sents_2 = segment_chapter(chapter, model_name="sat-3l-sm", cache=cache, segmenter=stub)
    assert sents_2 == sents_1
    assert stub.calls == 1


def test_align_handles_all_seven_transitions() -> None:
    embedder = FakeSemanticEmbedder(dim=256)

    src = [
        "EN: [S01] The ship left Gibraltar.",
        "EN: [S02] [S03] Crete rose from the sea and greeted the sailors.",  # 1:2 split
        "EN: [S04] The harbor was wide.",  # 2:1 merge (part 1)
        "EN: [S05] The stone walls were tall.",  # 2:1 merge (part 2)
        "EN: [SRC_ONLY_NOTE] Footnote accidentally left in source.",  # 1:0 skip
        "EN: [S06] [S07] [S08] Trade, art, and law flourished across the island.",  # 1:3 split
        "EN: [S09] Kings ruled Knossos.",  # 3:1 merge (part 1)
        "EN: [S10] Palaces held vast storerooms.",  # 3:1 merge (part 2)
        "EN: [S11] Merchants kept clay tablets.",  # 3:1 merge (part 3)
        "EN: [S12] Then the bronze age ended.",  # 1:1
    ]

    tgt = [
        "FA: [S01] کشتی جبل‌الطارق را ترک کرد.",
        "FA: [S02] کرت از میان دریا سر برآورد.",
        "FA: [S03] و به ملوانان خوشامد گفت.",
        "FA: [S04] [S05] بندرگاه وسیع بود و دیوارهای سنگی بلندی داشت.",
        "FA: [S06] تجارت رونق گرفت.",
        "FA: [S07] هنر شکوفا شد.",
        "FA: [S08] و قانون در سراسر جزیره برقرار گشت.",
        "FA: [TGT_ONLY_EXTRA] توضیح اضافی مترجم در متن هدف.",  # 0:1 skip
        "FA: [S09] [S10] [S11] پادشاهان در کنوسوس با انبارهای بزرگ و لوح‌های گلی حکومت می‌کردند.",
        "FA: [S12] سپس عصر مفرغ به پایان رسید.",
    ]

    aligned = align_sentences(src, tgt, embedder=embedder, use_cache=False)
    types = [a.alignment_type for a in aligned]

    assert types == ["1:1", "1:2", "2:1", "1:0", "1:3", "0:1", "3:1", "1:1"]

    # Matched beads should score near 1.0; skipped beads must score 0.0
    for item in aligned:
        if item.alignment_type in ("1:0", "0:1"):
            assert item.similarity == 0.0
        else:
            assert item.similarity > 0.99


def test_align_rejects_unrelated_pair_into_skips() -> None:
    embedder = FakeSemanticEmbedder(dim=256)
    aligned = align_sentences(
        ["EN: [UNRELATED_A]"],
        ["FA: [UNRELATED_B]"],
        embedder=embedder,
        use_cache=False,
    )
    assert sorted(a.alignment_type for a in aligned) == ["0:1", "1:0"]
    assert all(a.similarity == 0.0 for a in aligned)


def test_align_embedding_cache_avoids_reencoding(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cache")
    embedder = FakeSemanticEmbedder(dim=128)
    src = ["[A1] First.", "[A2] Second.", "[A3] Third."]
    tgt = ["[A1] اول.", "[A2] دوم.", "[A3] سوم."]

    first = align_sentences(src, tgt, embedder=embedder, cache=cache, use_cache=True)
    calls_after_first = embedder.encode_calls
    assert calls_after_first > 0

    second = align_sentences(src, tgt, embedder=embedder, cache=cache, use_cache=True)
    assert second == first
    assert embedder.encode_calls == calls_after_first


def test_banded_dp_scales_across_long_chapter_with_mid_insertion() -> None:
    embedder = FakeSemanticEmbedder(dim=512)
    n_pairs = 220
    src = [f"[TAG_{i:03d}]" for i in range(n_pairs)]
    # Insert 12 extra target-only sentences in the middle to test band resilience
    tgt = (
        [f"[TAG_{i:03d}]" for i in range(100)]
        + [f"[EXTRA_{k:02d}]" for k in range(12)]
        + [f"[TAG_{i:03d}]" for i in range(100, n_pairs)]
    )

    aligned = align_sentences(src, tgt, embedder=embedder, use_cache=False)
    matched = [a for a in aligned if a.alignment_type == "1:1"]
    skipped = [a for a in aligned if a.alignment_type == "0:1"]

    assert len(matched) == n_pairs
    assert len(skipped) == 12


def test_compute_pair_similarity_and_empty_edge_cases() -> None:
    embedder = FakeSemanticEmbedder(dim=64)
    assert compute_pair_similarity("[K1]", "[K1]", embedder=embedder) > 0.99
    assert compute_pair_similarity("", "[K1]", embedder=embedder) == 0.0
    assert align_sentences([], [], embedder=embedder, use_cache=False) == []
    only_tgt = align_sentences([], ["[K1]"], embedder=embedder, use_cache=False)
    assert only_tgt == [RawAlignment("", "[K1]", "0:1", 0.0)]