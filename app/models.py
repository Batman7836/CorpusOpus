from datetime import datetime, timezone
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PairStatus(str, Enum):
    ACCEPTED = "accepted"
    REVIEW = "review"
    DROPPED = "dropped"


class JobStage(str, Enum):
    QUEUED = "queued"
    LOAD = "load"
    SEGMENT = "segment"
    ALIGN = "align"
    SCORE_EXPORT = "score_export"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ExportFormat(str, Enum):
    TMX = "tmx"
    JSONL = "jsonl"
    TSV = "tsv"
    PARQUET = "parquet"


class ChapterFilePair(BaseModel):
    chapter_index: int
    chapter_label: str
    src_filename: str
    tgt_filename: str
    src_path: str
    tgt_path: str


class ChapterInput(BaseModel):
    filename: str
    sha256: str
    lang: str
    paragraphs: list[str]
    text: str


class AlignedPair(BaseModel):
    id: str
    chapter_index: int = 0
    chapter_label: str = ""
    src_text: str
    tgt_text: str
    alignment_type: str  # "1:1", "1:2", "2:1", "1:3", "3:1", "1:0", "0:1"
    similarity: float
    length_ratio: float
    status: PairStatus
    edited: bool = False


class JobConfig(BaseModel):
    src_lang: str = "en"
    tgt_lang: str = "fa"
    sat_model: str = "sat-3l-sm"
    accept_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    review_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    min_length_ratio: float = Field(default=0.35, gt=0.0)
    max_length_ratio: float = Field(default=2.80, gt=0.0)
    use_cache: bool = True


class JobProgress(BaseModel):
    stage: JobStage = JobStage.QUEUED
    percent: float = 0.0
    message: str = "Queued"
    details: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=utc_now)


class JobSummary(BaseModel):
    chapters_processed: int = 0
    total_pairs: int = 0
    accepted: int = 0
    review: int = 0
    dropped: int = 0
    avg_similarity: float = 0.0
    src_sentences: int = 0
    tgt_sentences: int = 0


class JobRecord(BaseModel):
    job_id: str
    job_label: str
    chapter_pairs: list[ChapterFilePair] = Field(default_factory=list)
    unmatched_src: list[str] = Field(default_factory=list)
    unmatched_tgt: list[str] = Field(default_factory=list)
    config: JobConfig
    progress: JobProgress = Field(default_factory=JobProgress)
    summary: JobSummary | None = None
    logs: list[str] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None


class PairUpdateRequest(BaseModel):
    src_text: str | None = None
    tgt_text: str | None = None
    status: PairStatus | None = None