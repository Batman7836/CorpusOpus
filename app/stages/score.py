from __future__ import annotations

from app.models import AlignedPair, JobConfig, JobSummary, PairStatus
from app.stages.align import RawAlignment

# Short dialogue/exclamations have naturally noisy char ratios and should rely on semantic score
_SHORT_TEXT_CHAR_LIMIT = 55


def compute_length_ratio(src_text: str, tgt_text: str) -> float:
    """Return len(src) / len(tgt) on stripped strings, or 0.0 if either side is empty."""
    src_len = len(src_text.strip())
    tgt_len = len(tgt_text.strip())
    if src_len == 0 or tgt_len == 0:
        return 0.0
    return round(src_len / tgt_len, 4)


def classify_pair(
    similarity: float,
    length_ratio: float,
    alignment_type: str,
    config: JobConfig,
    *,
    src_len: int | None = None,
    tgt_len: int | None = None,
) -> PairStatus:
    """Assign a pair to accepted, review, or dropped based on similarity and length ratio."""
    if alignment_type in ("1:0", "0:1") or length_ratio <= 0.0:
        return PairStatus.DROPPED

    if similarity < config.review_threshold:
        return PairStatus.DROPPED

    is_short = (
        src_len is not None
        and tgt_len is not None
        and max(src_len, tgt_len) <= _SHORT_TEXT_CHAR_LIMIT
    )
    strict_ratio_ok = config.min_length_ratio <= length_ratio <= config.max_length_ratio
    relaxed_ratio_ok = 0.18 <= length_ratio <= 4.50
    high_confidence = similarity >= min(0.88, config.accept_threshold + 0.10)

    if similarity >= config.accept_threshold and (
        strict_ratio_ok or is_short or (high_confidence and relaxed_ratio_ok)
    ):
        return PairStatus.ACCEPTED

    return PairStatus.REVIEW


def score_and_triage(
    raw_alignments: list[RawAlignment],
    config: JobConfig,
    *,
    chapter_index: int = 0,
    chapter_label: str = "",
) -> list[AlignedPair]:
    """Convert one chapter's raw DP alignments into scored, triaged AlignedPair records."""
    pairs: list[AlignedPair] = []
    prefix = f"ch{chapter_index + 1:02d}_" if chapter_label else ""

    for idx, item in enumerate(raw_alignments, start=1):
        sim = round(float(item.similarity), 4)
        src_stripped = item.src_text.strip()
        tgt_stripped = item.tgt_text.strip()
        ratio = compute_length_ratio(src_stripped, tgt_stripped)
        status = classify_pair(
            sim,
            ratio,
            item.alignment_type,
            config,
            src_len=len(src_stripped),
            tgt_len=len(tgt_stripped),
        )
        pairs.append(
            AlignedPair(
                id=f"{prefix}p_{idx:05d}",
                chapter_index=chapter_index,
                chapter_label=chapter_label,
                src_text=item.src_text,
                tgt_text=item.tgt_text,
                alignment_type=item.alignment_type,
                similarity=sim,
                length_ratio=ratio,
                status=status,
                edited=False,
            )
        )
    return pairs


def rescore_pair(
    pair: AlignedPair,
    config: JobConfig,
    *,
    src_text: str | None = None,
    tgt_text: str | None = None,
    similarity: float | None = None,
    explicit_status: PairStatus | None = None,
    alignment_type: str | None = None,
) -> AlignedPair:
    """Update a pair after UI edits or row merges and recompute ratio and status."""
    new_src = pair.src_text if src_text is None else src_text.strip()
    new_tgt = pair.tgt_text if tgt_text is None else tgt_text.strip()
    new_sim = pair.similarity if similarity is None else round(float(similarity), 4)
    new_type = pair.alignment_type if alignment_type is None else alignment_type
    new_ratio = compute_length_ratio(new_src, new_tgt)

    if explicit_status is not None:
        new_status = explicit_status
    else:
        new_status = classify_pair(
            new_sim,
            new_ratio,
            new_type,
            config,
            src_len=len(new_src),
            tgt_len=len(new_tgt),
        )

    return pair.model_copy(
        update={
            "src_text": new_src,
            "tgt_text": new_tgt,
            "alignment_type": new_type,
            "similarity": new_sim,
            "length_ratio": new_ratio,
            "status": new_status,
            "edited": True,
        }
    )


def compute_summary(
    pairs: list[AlignedPair],
    *,
    chapters_processed: int = 1,
    src_sentences: int = 0,
    tgt_sentences: int = 0,
) -> JobSummary:
    """Aggregate status counts and mean similarity across all chapters in a combined corpus."""
    accepted = sum(1 for p in pairs if p.status == PairStatus.ACCEPTED)
    review = sum(1 for p in pairs if p.status == PairStatus.REVIEW)
    dropped = sum(1 for p in pairs if p.status == PairStatus.DROPPED)

    matched_sims = [
        p.similarity
        for p in pairs
        if p.src_text.strip() and p.tgt_text.strip() and p.alignment_type not in ("1:0", "0:1")
    ]
    avg_sim = round(sum(matched_sims) / len(matched_sims), 4) if matched_sims else 0.0

    return JobSummary(
        chapters_processed=chapters_processed,
        total_pairs=len(pairs),
        accepted=accepted,
        review=review,
        dropped=dropped,
        avg_similarity=avg_sim,
        src_sentences=src_sentences,
        tgt_sentences=tgt_sentences,
    )