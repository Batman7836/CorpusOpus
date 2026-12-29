from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any

from app.cache import DiskCache
from app.config import settings
from app.models import (
    AlignedPair,
    ExportFormat,
    JobConfig,
    JobProgress,
    JobRecord,
    JobStage,
    JobSummary,
    PairStatus,
    PairUpdateRequest,
    utc_now,
)
from app.stages.align import EmbedderProtocol, align_sentences, compute_pair_similarity
from app.stages.export import export_corpus
from app.stages.load import PairingResult, load_chapter
from app.stages.score import compute_summary, rescore_pair, score_and_triage
from app.stages.segment import SentenceSplitterProtocol, segment_chapter

TERMINAL_STAGES = {JobStage.COMPLETED, JobStage.FAILED, JobStage.CANCELLED}


class JobCancelledError(Exception):
    """Raised internally when a running job is cancelled by the user."""


def _atomic_write_text(target: Path, text: str) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)
    return target


def _safe_filename_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-\u0600-\u06ff]+", "_", (name or "corpus").strip())
    return cleaned.strip("_") or "corpus"


def _combine_alignment_types(left: str, right: str) -> str:
    try:
        l_src, l_tgt = (int(x) for x in left.split(":", 1))
        r_src, r_tgt = (int(x) for x in right.split(":", 1))
        return f"{l_src + r_src}:{l_tgt + r_tgt}"
    except Exception:
        return "merged"


def _join_text(left: str, right: str) -> str:
    parts = [p.strip() for p in (left, right) if p and p.strip()]
    return " ".join(parts)


class JobManager:
    """Thread-safe batch job orchestrator with disk persistence and SSE pub/sub."""

    def __init__(
        self,
        *,
        jobs_dir: Path | None = None,
        cache_dir: Path | None = None,
        output_dir: Path | None = None,
        upload_dir: Path | None = None,
        segmenter: SentenceSplitterProtocol | None = None,
        embedder: EmbedderProtocol | None = None,
    ) -> None:
        self.jobs_dir = jobs_dir or settings.jobs_dir
        self.output_dir = output_dir or settings.output_dir
        self.upload_dir = upload_dir or settings.upload_dir
        self.cache = DiskCache(cache_dir or settings.cache_dir)

        for d in (self.jobs_dir, self.output_dir, self.upload_dir):
            d.mkdir(parents=True, exist_ok=True)

        self._segmenter = segmenter
        self._embedder = embedder

        self._lock = threading.RLock()
        self._jobs: dict[str, JobRecord] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}

        self._load_existing_jobs()

    def _job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def _job_meta_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "job.json"

    def _job_pairs_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "pairs.json"

    def _load_existing_jobs(self) -> None:
        for meta_file in self.jobs_dir.glob("*/job.json"):
            try:
                record = JobRecord.model_validate_json(meta_file.read_text(encoding="utf-8"))
                # Any non-terminal job left over from a previous server crash is marked failed
                if record.progress.stage not in TERMINAL_STAGES:
                    record.progress = JobProgress(
                        stage=JobStage.FAILED,
                        percent=record.progress.percent,
                        message="Interrupted by server restart.",
                    )
                    record.error = "Interrupted by server restart."
                    record.finished_at = utc_now()
                    self._save_job_unlocked(record)
                self._jobs[record.job_id] = record
            except Exception:
                continue

    def _save_job_unlocked(self, record: JobRecord) -> None:
        _atomic_write_text(self._job_meta_path(record.job_id), record.model_dump_json(indent=2))

    def _save_pairs_unlocked(self, job_id: str, pairs: list[AlignedPair]) -> None:
        payload = [p.model_dump(mode="json") for p in pairs]
        _atomic_write_text(
            self._job_pairs_path(job_id),
            json.dumps(payload, ensure_ascii=False),
        )

    def _load_pairs_unlocked(self, job_id: str) -> list[AlignedPair]:
        path = self._job_pairs_path(job_id)
        if not path.exists():
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [AlignedPair.model_validate(item) for item in raw]

    def _snapshot_event(self, record: JobRecord) -> dict[str, Any]:
        return {
            "job_id": record.job_id,
            "stage": record.progress.stage.value,
            "percent": round(record.progress.percent, 1),
            "message": record.progress.message,
            "details": record.progress.details,
            "summary": record.summary.model_dump(mode="json") if record.summary else None,
            "error": record.error,
            "logs_tail": record.logs[-15:],
            "terminal": record.progress.stage in TERMINAL_STAGES,
        }

    def _broadcast(self, record: JobRecord) -> None:
        payload = self._snapshot_event(record)
        with self._lock:
            subs = list(self._subscribers.get(record.job_id, []))
        for loop, queue in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, payload)

    def subscribe(
        self, job_id: str, loop: asyncio.AbstractEventLoop
    ) -> tuple[asyncio.Queue[dict[str, Any]], dict[str, Any] | None]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return queue, None
            initial = self._snapshot_event(record)
            if record.progress.stage not in TERMINAL_STAGES:
                self._subscribers.setdefault(job_id, []).append((loop, queue))
            return queue, initial

    def unsubscribe(self, job_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id)
            if not subs:
                return
            self._subscribers[job_id] = [(lp, q) for lp, q in subs if q is not queue]
            if not self._subscribers[job_id]:
                self._subscribers.pop(job_id, None)

    def _update_progress(
        self,
        job_id: str,
        *,
        stage: JobStage,
        percent: float,
        message: str,
        details: dict[str, Any] | None = None,
        log: str | None = None,
    ) -> JobRecord:
        with self._lock:
            record = self._jobs[job_id]
            record.progress = JobProgress(
                stage=stage,
                percent=max(0.0, min(100.0, round(percent, 1))),
                message=message,
                details=details or {},
                updated_at=utc_now(),
            )
            if log:
                record.logs.append(log)
            self._save_job_unlocked(record)
            snapshot_rec = record.model_copy(deep=True)
        self._broadcast(snapshot_rec)
        return snapshot_rec

    def _check_cancelled(self, job_id: str) -> None:
        flag = self._cancel_flags.get(job_id)
        if flag is not None and flag.is_set():
            raise JobCancelledError("Cancelled by user.")

    def create_job(
        self,
        *,
        job_label: str,
        pairing: PairingResult,
        config: JobConfig,
        job_id: str | None = None,
    ) -> JobRecord:
        if not pairing.pairs:
            raise ValueError("Cannot create a job with zero matched chapter pairs.")

        jid = job_id or uuid.uuid4().hex[:12]
        record = JobRecord(
            job_id=jid,
            job_label=job_label.strip() or f"corpus_{jid}",
            chapter_pairs=pairing.pairs,
            unmatched_src=pairing.unmatched_src,
            unmatched_tgt=pairing.unmatched_tgt,
            config=config,
            progress=JobProgress(
                stage=JobStage.QUEUED,
                percent=0.0,
                message=f"Queued {len(pairing.pairs)} chapter(s) for alignment.",
                details={"total_chapters": len(pairing.pairs), "current_chapter": 0},
            ),
            logs=[f"Paired {len(pairing.pairs)} chapter(s)."],
        )

        with self._lock:
            self._jobs[jid] = record
            self._cancel_flags[jid] = threading.Event()
            self._save_job_unlocked(record)

        return record.model_copy(deep=True)

    def start_job(self, job_id: str) -> None:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Unknown job: {job_id}")
            self._cancel_flags.setdefault(job_id, threading.Event())

        worker = threading.Thread(
            target=self._run_job,
            args=(job_id,),
            name=f"corpus-job-{job_id}",
            daemon=True,
        )
        worker.start()

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            record = self._jobs[job_id].model_copy(deep=True)

        cfg = record.config
        total_chapters = len(record.chapter_pairs)
        combined_pairs: list[AlignedPair] = []
        total_src_sents = 0
        total_tgt_sents = 0

        try:
            for idx, ch_pair in enumerate(record.chapter_pairs):
                self._check_cancelled(job_id)
                base_pct = (idx / total_chapters) * 95.0
                span_pct = 95.0 / total_chapters
                ch_tag = f"Chapter {idx + 1}/{total_chapters} ({ch_pair.chapter_label})"
                base_details = {
                    "current_chapter": idx + 1,
                    "total_chapters": total_chapters,
                    "chapter_label": ch_pair.chapter_label,
                    "src_filename": ch_pair.src_filename,
                    "tgt_filename": ch_pair.tgt_filename,
                }

                # Stage 1: Load & normalize pre-cleaned chapter files
                self._update_progress(
                    job_id,
                    stage=JobStage.LOAD,
                    percent=base_pct + span_pct * 0.05,
                    message=f"{ch_tag} — Loading chapter files...",
                    details=base_details,
                    log=f"[{ch_pair.chapter_label}] Loading {ch_pair.src_filename} <-> {ch_pair.tgt_filename}",
                )
                src_chapter = load_chapter(Path(ch_pair.src_path), lang=cfg.src_lang)
                tgt_chapter = load_chapter(Path(ch_pair.tgt_path), lang=cfg.tgt_lang)
                self._check_cancelled(job_id)

                # Stage 2: Neural sentence segmentation (wtpsplit SaT)
                self._update_progress(
                    job_id,
                    stage=JobStage.SEGMENT,
                    percent=base_pct + span_pct * 0.20,
                    message=f"{ch_tag} — Segmenting sentences ({cfg.sat_model})...",
                    details=base_details,
                )
                src_sents = segment_chapter(
                    src_chapter,
                    model_name=cfg.sat_model,
                    cache=self.cache,
                    use_cache=cfg.use_cache,
                    segmenter=self._segmenter,
                )
                tgt_sents = segment_chapter(
                    tgt_chapter,
                    model_name=cfg.sat_model,
                    cache=self.cache,
                    use_cache=cfg.use_cache,
                    segmenter=self._segmenter,
                )
                total_src_sents += len(src_sents)
                total_tgt_sents += len(tgt_sents)
                self._check_cancelled(job_id)

                sent_details = {
                    **base_details,
                    "chapter_src_sentences": len(src_sents),
                    "chapter_tgt_sentences": len(tgt_sents),
                    "total_src_sentences": total_src_sents,
                    "total_tgt_sentences": total_tgt_sents,
                }

                # Stage 3: LaBSE window embeddings + banded DP alignment
                def _on_align_step(msg: str, frac: float) -> None:
                    self._check_cancelled(job_id)
                    self._update_progress(
                        job_id,
                        stage=JobStage.ALIGN,
                        percent=base_pct + span_pct * (0.35 + 0.55 * frac),
                        message=f"{ch_tag} — {msg}",
                        details=sent_details,
                    )

                self._update_progress(
                    job_id,
                    stage=JobStage.ALIGN,
                    percent=base_pct + span_pct * 0.35,
                    message=f"{ch_tag} — Aligning {len(src_sents)} ↔ {len(tgt_sents)} sentences...",
                    details=sent_details,
                    log=f"[{ch_pair.chapter_label}] Segmented {len(src_sents)} src / {len(tgt_sents)} tgt sentences.",
                )
                raw_alignments = align_sentences(
                    src_sents,
                    tgt_sents,
                    embedder=self._embedder,
                    model_name=settings.embedding_model,
                    batch_size=settings.embed_batch_size,
                    cache=self.cache,
                    use_cache=cfg.use_cache,
                    progress_cb=_on_align_step,
                )
                self._check_cancelled(job_id)

                # Stage 4: Score & triage this chapter
                ch_pairs = score_and_triage(
                    raw_alignments,
                    cfg,
                    chapter_index=ch_pair.chapter_index,
                    chapter_label=ch_pair.chapter_label,
                )
                combined_pairs.extend(ch_pairs)
                acc_count = sum(1 for p in ch_pairs if p.status == PairStatus.ACCEPTED)
                rev_count = sum(1 for p in ch_pairs if p.status == PairStatus.REVIEW)
                self._update_progress(
                    job_id,
                    stage=JobStage.SCORE_EXPORT,
                    percent=base_pct + span_pct * 0.98,
                    message=f"{ch_tag} — Scored {len(ch_pairs)} pairs ({acc_count} accepted, {rev_count} review).",
                    details=sent_details,
                    log=f"[{ch_pair.chapter_label}] Done: {acc_count} accepted, {rev_count} review, {len(ch_pairs) - acc_count - rev_count} dropped.",
                )

            summary = compute_summary(
                combined_pairs,
                chapters_processed=total_chapters,
                src_sentences=total_src_sents,
                tgt_sentences=total_tgt_sents,
            )

            with self._lock:
                self._save_pairs_unlocked(job_id, combined_pairs)
                rec = self._jobs[job_id]
                rec.summary = summary
                rec.finished_at = utc_now()
                rec.progress = JobProgress(
                    stage=JobStage.COMPLETED,
                    percent=100.0,
                    message=(
                        f"Completed {total_chapters} chapter(s): "
                        f"{summary.accepted} accepted, {summary.review} review, {summary.dropped} dropped."
                    ),
                    details={
                        "current_chapter": total_chapters,
                        "total_chapters": total_chapters,
                    },
                    updated_at=utc_now(),
                )
                rec.logs.append(rec.progress.message)
                self._save_job_unlocked(rec)
                done_copy = rec.model_copy(deep=True)
            self._broadcast(done_copy)

        except JobCancelledError:
            with self._lock:
                rec = self._jobs[job_id]
                rec.finished_at = utc_now()
                rec.progress = JobProgress(
                    stage=JobStage.CANCELLED,
                    percent=rec.progress.percent,
                    message="Job cancelled by user.",
                    details=rec.progress.details,
                    updated_at=utc_now(),
                )
                rec.logs.append("Job cancelled by user.")
                self._save_job_unlocked(rec)
                cancel_copy = rec.model_copy(deep=True)
            self._broadcast(cancel_copy)

        except Exception as exc:
            with self._lock:
                rec = self._jobs[job_id]
                rec.error = str(exc)
                rec.finished_at = utc_now()
                rec.progress = JobProgress(
                    stage=JobStage.FAILED,
                    percent=rec.progress.percent,
                    message=f"Failed: {exc}",
                    details=rec.progress.details,
                    updated_at=utc_now(),
                )
                rec.logs.append(f"ERROR: {exc}")
                self._save_job_unlocked(rec)
                err_copy = rec.model_copy(deep=True)
            self._broadcast(err_copy)

        finally:
            with self._lock:
                self._cancel_flags.pop(job_id, None)

    def cancel_job(self, job_id: str) -> JobRecord:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise KeyError(f"Unknown job: {job_id}")
            if rec.progress.stage in TERMINAL_STAGES:
                return rec.model_copy(deep=True)
            flag = self._cancel_flags.get(job_id)
            if flag is not None:
                flag.set()
            rec.logs.append("Cancellation requested...")
            self._save_job_unlocked(rec)
            return rec.model_copy(deep=True)

    def list_jobs(self) -> list[JobRecord]:
        with self._lock:
            records = [r.model_copy(deep=True) for r in self._jobs.values()]
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            rec = self._jobs.get(job_id)
            return rec.model_copy(deep=True) if rec else None

    def get_pairs(
        self,
        job_id: str,
        *,
        status: PairStatus | None = None,
        chapter_index: int | None = None,
        query: str | None = None,
    ) -> list[AlignedPair]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Unknown job: {job_id}")
            pairs = self._load_pairs_unlocked(job_id)

        if status is not None:
            pairs = [p for p in pairs if p.status == status]
        if chapter_index is not None:
            pairs = [p for p in pairs if p.chapter_index == chapter_index]
        if query and query.strip():
            needle = query.strip().lower()
            pairs = [
                p
                for p in pairs
                if needle in p.src_text.lower() or needle in p.tgt_text.lower()
            ]
        return pairs

    def update_pair(
        self,
        job_id: str,
        pair_id: str,
        req: PairUpdateRequest,
    ) -> tuple[AlignedPair, JobSummary]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise KeyError(f"Unknown job: {job_id}")
            pairs = self._load_pairs_unlocked(job_id)
            idx = next((i for i, p in enumerate(pairs) if p.id == pair_id), None)
            if idx is None:
                raise KeyError(f"Pair '{pair_id}' not found in job '{job_id}'.")

            current = pairs[idx]
            text_changed = (
                (req.src_text is not None and req.src_text.strip() != current.src_text)
                or (req.tgt_text is not None and req.tgt_text.strip() != current.tgt_text)
            )
            new_src = current.src_text if req.src_text is None else req.src_text.strip()
            new_tgt = current.tgt_text if req.tgt_text is None else req.tgt_text.strip()
            cfg = rec.config

        # Compute embedding similarity outside the lock if text changed
        new_sim: float | None = None
        if text_changed:
            new_sim = compute_pair_similarity(
                new_src,
                new_tgt,
                embedder=self._embedder,
                model_name=settings.embedding_model,
            )

        with self._lock:
            rec = self._jobs[job_id]
            pairs = self._load_pairs_unlocked(job_id)
            idx = next((i for i, p in enumerate(pairs) if p.id == pair_id), None)
            if idx is None:
                raise KeyError(f"Pair '{pair_id}' not found in job '{job_id}'.")

            updated = rescore_pair(
                pairs[idx],
                cfg,
                src_text=req.src_text,
                tgt_text=req.tgt_text,
                similarity=new_sim,
                explicit_status=req.status,
            )
            pairs[idx] = updated
            self._save_pairs_unlocked(job_id, pairs)

            prev_summary = rec.summary or JobSummary(chapters_processed=len(rec.chapter_pairs))
            new_summary = compute_summary(
                pairs,
                chapters_processed=prev_summary.chapters_processed or len(rec.chapter_pairs),
                src_sentences=prev_summary.src_sentences,
                tgt_sentences=prev_summary.tgt_sentences,
            )
            rec.summary = new_summary
            self._save_job_unlocked(rec)
            return updated, new_summary

    def merge_with_next(self, job_id: str, pair_id: str) -> tuple[AlignedPair, str, JobSummary]:
        """Merge a pair with the immediately following pair inside the same chapter and rescore."""
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise KeyError(f"Unknown job: {job_id}")
            pairs = self._load_pairs_unlocked(job_id)
            idx = next((i for i, p in enumerate(pairs) if p.id == pair_id), None)
            if idx is None:
                raise KeyError(f"Pair '{pair_id}' not found in job '{job_id}'.")
            if idx + 1 >= len(pairs):
                raise ValueError("No following pair exists to merge with.")

            cur_pair = pairs[idx]
            nxt_pair = pairs[idx + 1]
            if cur_pair.chapter_index != nxt_pair.chapter_index:
                raise ValueError(
                    f"Cannot merge across chapter boundary "
                    f"('{cur_pair.chapter_label}' -> '{nxt_pair.chapter_label}')."
                )

            merged_src = _join_text(cur_pair.src_text, nxt_pair.src_text)
            merged_tgt = _join_text(cur_pair.tgt_text, nxt_pair.tgt_text)
            merged_type = _combine_alignment_types(cur_pair.alignment_type, nxt_pair.alignment_type)
            cfg = rec.config

        # Recompute LaBSE similarity for the merged pair outside the lock
        merged_sim = compute_pair_similarity(
            merged_src,
            merged_tgt,
            embedder=self._embedder,
            model_name=settings.embedding_model,
        )

        with self._lock:
            rec = self._jobs[job_id]
            pairs = self._load_pairs_unlocked(job_id)
            idx = next((i for i, p in enumerate(pairs) if p.id == pair_id), None)
            if idx is None or idx + 1 >= len(pairs):
                raise ValueError("Target pair changed concurrently; please retry merge.")
            if pairs[idx].chapter_index != pairs[idx + 1].chapter_index:
                raise ValueError("Cannot merge across chapter boundary.")

            removed_id = pairs[idx + 1].id
            merged_pair = rescore_pair(
                pairs[idx],
                cfg,
                src_text=merged_src,
                tgt_text=merged_tgt,
                similarity=merged_sim,
                alignment_type=merged_type,
            )
            pairs[idx] = merged_pair
            del pairs[idx + 1]
            self._save_pairs_unlocked(job_id, pairs)

            prev_summary = rec.summary or JobSummary(chapters_processed=len(rec.chapter_pairs))
            new_summary = compute_summary(
                pairs,
                chapters_processed=prev_summary.chapters_processed or len(rec.chapter_pairs),
                src_sentences=prev_summary.src_sentences,
                tgt_sentences=prev_summary.tgt_sentences,
            )
            rec.summary = new_summary
            self._save_job_unlocked(rec)
            return merged_pair, removed_id, new_summary

    def export_job(
        self,
        job_id: str,
        fmt: ExportFormat,
        *,
        include_review: bool = False,
    ) -> tuple[Path, str]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise KeyError(f"Unknown job: {job_id}")
            pairs = self._load_pairs_unlocked(job_id)
            cfg = rec.config
            stem = _safe_filename_stem(rec.job_label)

        statuses = {PairStatus.ACCEPTED, PairStatus.REVIEW} if include_review else {PairStatus.ACCEPTED}
        download_name = f"{stem}_{cfg.src_lang}_{cfg.tgt_lang}.{fmt.value}"
        out_path = self.output_dir / job_id / download_name

        export_corpus(
            pairs,
            out_path,
            fmt,
            src_lang=cfg.src_lang,
            tgt_lang=cfg.tgt_lang,
            statuses=statuses,
        )
        return out_path, download_name