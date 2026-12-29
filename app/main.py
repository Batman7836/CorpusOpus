from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings
from app.corpus_export import router as corpus_export_router
from app.model_manager import model_manager
from app.models import (
    ExportFormat,
    JobConfig,
    JobRecord,
    PairStatus,
    PairUpdateRequest,
)
from app.pipeline import JobManager
from app.stages.load import (
    SUPPORTED_CHAPTER_EXTS,
    discover_chapter_files,
    pair_chapter_files,
)

_EXPORT_MEDIA_TYPES: dict[ExportFormat, str] = {
    ExportFormat.TMX: "application/xml; charset=utf-8",
    ExportFormat.JSONL: "application/x-ndjson; charset=utf-8",
    ExportFormat.TSV: "text/tab-separated-values; charset=utf-8",
    ExportFormat.PARQUET: "application/octet-stream",
}


class PreviewPairingRequest(BaseModel):
    src_filenames: list[str] = Field(default_factory=list)
    tgt_filenames: list[str] = Field(default_factory=list)
    src_lang: str = "en"
    tgt_lang: str = "fa"


class LocalPathJobRequest(BaseModel):
    src_path: str
    tgt_path: str
    job_label: str = ""
    config: JobConfig = Field(default_factory=JobConfig)


class RenameJobRequest(BaseModel):
    job_label: str = Field(..., min_length=1, max_length=160)


def _validate_job_id(job_id: str) -> None:
    if not job_id or "/" in job_id or "\\" in job_id or ".." in job_id:
        raise HTTPException(status_code=400, detail="Invalid job ID.")


def _clean_upload_basename(raw_name: str | None) -> str:
    # Handle folder-prefixed paths sent by webkitdirectory on Windows/macOS/Linux
    normalized = (raw_name or "").replace("\\", "/")
    return Path(normalized).name


def _partition_supported_names(names: list[str]) -> tuple[list[Path], list[str]]:
    supported: list[Path] = []
    ignored: list[str] = []
    for raw in names:
        base = _clean_upload_basename(raw)
        if not base or base.startswith("."):
            if base:
                ignored.append(base)
            continue
        p = Path(base)
        if p.suffix.lower() in SUPPORTED_CHAPTER_EXTS:
            supported.append(p)
        else:
            ignored.append(base)
    return supported, ignored


async def _save_uploaded_files(files: list[UploadFile], target_dir: Path) -> tuple[list[Path], list[str]]:
    target_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    ignored: list[str] = []
    seen_names: set[str] = set()

    for upload in files:
        base = _clean_upload_basename(upload.filename)
        if not base or base.startswith(".") or Path(base).suffix.lower() not in SUPPORTED_CHAPTER_EXTS:
            if base:
                ignored.append(base)
            await upload.close()
            continue

        # Avoid collisions if nested subfolders contain identical filenames
        final_name = base
        counter = 2
        while final_name.lower() in seen_names:
            p = Path(base)
            final_name = f"{p.stem}_{counter}{p.suffix}"
            counter += 1
        seen_names.add(final_name.lower())

        dest = target_dir / final_name
        content = await upload.read()
        dest.write_bytes(content)
        await upload.close()
        saved.append(dest)

    return saved, ignored


def create_app(manager: JobManager | None = None) -> FastAPI:
    app = FastAPI(title="CorpusBuilder", version="2.0.0")
    job_manager = manager or JobManager()
    app.state.job_manager = job_manager
    app.include_router(corpus_export_router)

    if settings.static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def root_index():
        index_file = settings.static_dir / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return JSONResponse(
            {
                "service": "CorpusBuilder API",
                "version": "2.0.0",
                "ui_ready": False,
                "docs": "/docs",
            }
        )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/model/status")
    def model_status() -> dict[str, Any]:
        return model_manager.get_status()

    @app.post("/api/model/download")
    def model_download() -> dict[str, Any]:
        return model_manager.start_download()

    @app.post("/api/preview-pairing")
    def preview_pairing(req: PreviewPairingRequest) -> dict[str, Any]:
        src_paths, ignored_src = _partition_supported_names(req.src_filenames)
        tgt_paths, ignored_tgt = _partition_supported_names(req.tgt_filenames)
        pairing = pair_chapter_files(
            src_paths,
            tgt_paths,
            src_lang=req.src_lang,
            tgt_lang=req.tgt_lang,
        )
        return {
            "pairs": [p.model_dump(mode="json") for p in pairing.pairs],
            "unmatched_src": pairing.unmatched_src,
            "unmatched_tgt": pairing.unmatched_tgt,
            "ignored_src": ignored_src,
            "ignored_tgt": ignored_tgt,
        }

    @app.post("/api/jobs", status_code=201)
    async def create_job_upload(
        src_files: list[UploadFile] = File(...),
        tgt_files: list[UploadFile] = File(...),
        src_lang: str = Form("en"),
        tgt_lang: str = Form("fa"),
        sat_model: str = Form(settings.default_sat_model),
        accept_threshold: float = Form(settings.accept_threshold),
        review_threshold: float = Form(settings.review_threshold),
        min_length_ratio: float = Form(settings.min_length_ratio),
        max_length_ratio: float = Form(settings.max_length_ratio),
        use_cache: bool = Form(True),
        job_label: str = Form(""),
    ):
        job_id = uuid.uuid4().hex[:12]
        job_upload_root = job_manager.upload_dir / job_id

        saved_src, _ = await _save_uploaded_files(src_files, job_upload_root / "src")
        saved_tgt, _ = await _save_uploaded_files(tgt_files, job_upload_root / "tgt")

        if not saved_src or not saved_tgt:
            raise HTTPException(
                status_code=400,
                detail="Both source and target must contain at least one supported file (.txt, .md, .docx).",
            )

        pairing = pair_chapter_files(saved_src, saved_tgt, src_lang=src_lang, tgt_lang=tgt_lang)
        if not pairing.pairs:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "No source and target chapters could be paired automatically.",
                    "unmatched_src": pairing.unmatched_src,
                    "unmatched_tgt": pairing.unmatched_tgt,
                },
            )

        cfg = JobConfig(
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            sat_model=sat_model,
            accept_threshold=accept_threshold,
            review_threshold=review_threshold,
            min_length_ratio=min_length_ratio,
            max_length_ratio=max_length_ratio,
            use_cache=use_cache,
        )
        default_label = (
            job_label.strip()
            or (
                Path(pairing.pairs[0].src_filename).stem
                if len(pairing.pairs) == 1
                else f"batch_{len(pairing.pairs)}_chapters"
            )
        )
        record = job_manager.create_job(
            job_label=default_label,
            pairing=pairing,
            config=cfg,
            job_id=job_id,
        )
        job_manager.start_job(record.job_id)
        return record

    @app.post("/api/jobs/from-paths", status_code=201)
    def create_job_from_paths(req: LocalPathJobRequest):
        try:
            src_files = discover_chapter_files(Path(req.src_path))
            tgt_files = discover_chapter_files(Path(req.tgt_path))
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        pairing = pair_chapter_files(
            src_files,
            tgt_files,
            src_lang=req.config.src_lang,
            tgt_lang=req.config.tgt_lang,
        )
        if not pairing.pairs:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "No chapter files matched between the provided paths.",
                    "unmatched_src": pairing.unmatched_src,
                    "unmatched_tgt": pairing.unmatched_tgt,
                },
            )

        label = req.job_label.strip() or Path(req.src_path).name
        record = job_manager.create_job(job_label=label, pairing=pairing, config=req.config)
        job_manager.start_job(record.job_id)
        return record

    @app.get("/api/jobs")
    def list_jobs():
        return {"jobs": [j.model_dump(mode="json") for j in job_manager.list_jobs()]}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        _validate_job_id(job_id)
        rec = job_manager.get_job(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return rec

    @app.patch("/api/jobs/{job_id}")
    def rename_job(job_id: str, req: RenameJobRequest):
        _validate_job_id(job_id)
        rec = job_manager.get_job(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

        new_label = req.job_label.strip()
        if not new_label:
            raise HTTPException(status_code=400, detail="Job name cannot be empty.")

        lock = getattr(job_manager, "_lock", None) or nullcontext()
        with lock:
            updated_rec = rec.model_copy(update={"job_label": new_label})
            for attr_val in vars(job_manager).values():
                if isinstance(attr_val, dict) and job_id in attr_val:
                    if isinstance(attr_val[job_id], JobRecord):
                        attr_val[job_id] = attr_val[job_id].model_copy(
                            update={"job_label": new_label}
                        )
                        updated_rec = attr_val[job_id]

            jobs_dir = Path(getattr(job_manager, "jobs_dir", settings.jobs_dir))
            job_dir = jobs_dir / job_id
            if job_dir.exists():
                tmp_path = job_dir / "job.json.tmp"
                tmp_path.write_text(updated_rec.model_dump_json(indent=2), encoding="utf-8")
                tmp_path.replace(job_dir / "job.json")

        return updated_rec

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, Any]:
        _validate_job_id(job_id)
        rec = job_manager.get_job(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

        stage = rec.progress.stage
        stage_val = stage.value if hasattr(stage, "value") else str(stage)
        if stage_val not in ("completed", "failed", "cancelled"):
            raise HTTPException(
                status_code=409,
                detail="Cannot delete an active job. Cancel it first.",
            )

        lock = getattr(job_manager, "_lock", None) or nullcontext()
        with lock:
            for attr_val in vars(job_manager).values():
                if isinstance(attr_val, dict) and job_id in attr_val:
                    attr_val.pop(job_id, None)

            jobs_dir = Path(getattr(job_manager, "jobs_dir", settings.jobs_dir))
            upload_dir = Path(getattr(job_manager, "upload_dir", settings.upload_dir))
            output_dir = Path(getattr(job_manager, "output_dir", settings.output_dir))

            for target in (jobs_dir / job_id, upload_dir / job_id, output_dir / job_id):
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)

        return {"deleted": True, "job_id": job_id}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        try:
            return job_manager.cancel_job(job_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}/events")
    async def stream_job_events(job_id: str):
        loop = asyncio.get_running_loop()
        queue, initial = job_manager.subscribe(job_id, loop)
        if initial is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

        async def _event_stream():
            try:
                yield f"data: {json.dumps(initial, ensure_ascii=False)}\n\n"
                if initial.get("terminal"):
                    return
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                        if event.get("terminal"):
                            return
                    except asyncio.TimeoutError:
                        # SSE comment keepalive prevents idle browser disconnects
                        yield ": keepalive\n\n"
            finally:
                job_manager.unsubscribe(job_id, queue)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/jobs/{job_id}/pairs")
    def list_job_pairs(
        job_id: str,
        status: PairStatus | None = Query(default=None),
        chapter_index: int | None = Query(default=None),
        q: str | None = Query(default=None),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=500, ge=1, le=5000),
    ):
        rec = job_manager.get_job(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        all_filtered = job_manager.get_pairs(
            job_id,
            status=status,
            chapter_index=chapter_index,
            query=q,
        )
        page = all_filtered[offset : offset + limit]
        return {
            "total": len(all_filtered),
            "offset": offset,
            "limit": limit,
            "summary": rec.summary.model_dump(mode="json") if rec.summary else None,
            "pairs": [p.model_dump(mode="json") for p in page],
        }

    @app.patch("/api/jobs/{job_id}/pairs/{pair_id}")
    def patch_pair(job_id: str, pair_id: str, req: PairUpdateRequest):
        try:
            pair, summary = job_manager.update_pair(job_id, pair_id, req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "pair": pair.model_dump(mode="json"),
            "summary": summary.model_dump(mode="json"),
        }

    @app.post("/api/jobs/{job_id}/pairs/{pair_id}/merge-next")
    def merge_pair_next(job_id: str, pair_id: str):
        try:
            merged, removed_id, summary = job_manager.merge_with_next(job_id, pair_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "pair": merged.model_dump(mode="json"),
            "removed_pair_id": removed_id,
            "summary": summary.model_dump(mode="json"),
        }

    @app.get("/api/jobs/{job_id}/export")
    def download_export(
        job_id: str,
        fmt: ExportFormat = Query(default=ExportFormat.TMX),
        include_review: bool = Query(default=False),
    ):
        try:
            out_path, filename = job_manager.export_job(
                job_id,
                fmt,
                include_review=include_review,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return FileResponse(
            path=out_path,
            filename=filename,
            media_type=_EXPORT_MEDIA_TYPES[fmt],
        )

    return app


app = create_app()