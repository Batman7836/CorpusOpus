from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from lxml import etree

from app.main import create_app
from app.pipeline import JobManager


class StubSegmenter:
    def split(self, texts: list[str]) -> list[list[str]]:
        return [[s.strip() for s in re.split(r"(?<=[.!?؟])\s+", t) if s.strip()] for t in texts]


class StubEmbedder:
    """Fast deterministic concept embedder for offline API tests."""

    def __init__(self, dim: int = 128, delay_sec: float = 0.0) -> None:
        self.dim = dim
        self.delay_sec = delay_sec

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 64,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        out = np.zeros((len(sentences), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(sentences):
            for tag in re.findall(r"\[([A-Z0-9_]+)\]", text):
                slot = sum((i + 1) * ord(ch) for i, ch in enumerate(tag)) % self.dim
                out[row_idx, slot] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            norms = np.where(norms > 1e-12, norms, 1.0)
            out = out / norms
        return out


def _make_test_client(tmp_path: Path, delay_sec: float = 0.0) -> TestClient:
    manager = JobManager(
        jobs_dir=tmp_path / "jobs",
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "outputs",
        upload_dir=tmp_path / "uploads",
        segmenter=StubSegmenter(),
        embedder=StubEmbedder(delay_sec=delay_sec),
    )
    return TestClient(create_app(manager=manager))


def _wait_for_terminal(client: TestClient, job_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        data = res.json()
        if data["progress"]["stage"] in ("completed", "failed", "cancelled"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_preview_pairing_handles_folders_and_ignored_files(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)
    res = client.post(
        "/api/preview-pairing",
        json={
            "src_filenames": [
                "en_book/ch01_en.txt",
                "en_book/ch02_en.txt",
                "en_book/extra_en.txt",
                "en_book/.DS_Store",
                "en_book/notes.pdf",
            ],
            "tgt_filenames": [
                "fa_book\\ch01_fa.txt",
                "fa_book\\ch02_fa.txt",
                "fa_book\\preface_fa.txt",
            ],
            "src_lang": "en",
            "tgt_lang": "fa",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert [(p["src_filename"], p["tgt_filename"]) for p in body["pairs"]] == [
        ("ch01_en.txt", "ch01_fa.txt"),
        ("ch02_en.txt", "ch02_fa.txt"),
    ]
    assert body["unmatched_src"] == ["extra_en.txt"]
    assert body["unmatched_tgt"] == ["preface_fa.txt"]
    assert sorted(body["ignored_src"]) == [".DS_Store", "notes.pdf"]


def test_batch_upload_sse_edit_merge_and_combined_exports(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    # Chapter 1 has 1 matched pair + 1 extra target-only orphan sentence (0:1)
    # Chapter 2 has 2 matched pairs
    files = [
        ("src_files", ("en/ch01_en.txt", b"[C1] Dawn broke over Crete. [C2] Sailors watched the sea.", "text/plain")),
        ("src_files", ("en/ch02_en.txt", b"[C3] Trade flourished across the island. [C4] Stone walls rose high.", "text/plain")),
        (
            "tgt_files",
            (
                "fa/ch01_fa.txt",
                "[C1] سپیده بر کرت دمید. [C2] ملوانان به دریا نگریستند. [ORPHAN_TGT] جمله اضافه.".encode("utf-8"),
                "text/plain",
            ),
        ),
        (
            "tgt_files",
            (
                "fa/ch02_fa.txt",
                "[C3] تجارت در جزیره رونق گرفت. [C4] دیوارهای سنگی برافراشته شدند.".encode("utf-8"),
                "text/plain",
            ),
        ),
    ]

    create_res = client.post(
        "/api/jobs",
        files=files,
        data={"src_lang": "en", "tgt_lang": "fa", "job_label": "Crete Book"},
    )
    assert create_res.status_code == 201
    job_id = create_res.json()["job_id"]

    final_job = _wait_for_terminal(client, job_id)
    assert final_job["progress"]["stage"] == "completed"
    assert final_job["summary"]["chapters_processed"] == 2
    assert final_job["summary"]["accepted"] == 4
    assert final_job["summary"]["dropped"] == 1

    # SSE endpoint emits valid terminal JSON payload cleanly without hanging
    sse_res = client.get(f"/api/jobs/{job_id}/events")
    assert sse_res.status_code == 200
    data_lines = [ln[6:] for ln in sse_res.text.splitlines() if ln.startswith("data: ")]
    assert len(data_lines) >= 1
    last_event = json.loads(data_lines[-1])
    assert last_event["stage"] == "completed"
    assert last_event["terminal"] is True

    # Filter pairs by chapter_index=0
    ch1_res = client.get(f"/api/jobs/{job_id}/pairs", params={"chapter_index": 0})
    assert ch1_res.status_code == 200
    ch1_pairs = ch1_res.json()["pairs"]
    assert len(ch1_pairs) == 3  # two 1:1 pairs + one 0:1 orphan
    assert ch1_pairs[2]["alignment_type"] == "0:1"

    # Merge the second pair in Chapter 1 with the trailing 0:1 orphan inside the same chapter
    merge_res = client.post(f"/api/jobs/{job_id}/pairs/{ch1_pairs[1]['id']}/merge-next")
    assert merge_res.status_code == 200
    merged = merge_res.json()["pair"]
    assert merged["alignment_type"] == "1:2"
    assert merged["edited"] is True
    assert "جمله اضافه" in merged["tgt_text"]
    assert merge_res.json()["removed_pair_id"] == ch1_pairs[2]["id"]

    # Attempting to merge the now-last pair of Chapter 1 into Chapter 2 must fail with 400
    bad_merge = client.post(f"/api/jobs/{job_id}/pairs/{ch1_pairs[1]['id']}/merge-next")
    assert bad_merge.status_code == 400
    assert "chapter boundary" in bad_merge.json()["detail"].lower()

    # Inline edit + explicit status update via PATCH
    patch_res = client.patch(
        f"/api/jobs/{job_id}/pairs/{ch1_pairs[1]['id']}",
        json={
            "src_text": "[C2] [ORPHAN_TGT] Sailors watched the sea closely.",
            "status": "accepted",
        },
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["pair"]["status"] == "accepted"
    assert patch_res.json()["pair"]["similarity"] > 0.99

    # Combined TMX export contains both chapters with x-chapter provenance
    tmx_res = client.get(f"/api/jobs/{job_id}/export", params={"fmt": "tmx"})
    assert tmx_res.status_code == 200
    root = etree.fromstring(tmx_res.content)
    tus = root.findall("./body/tu")
    assert len(tus) == 4
    chapters = [tu.find("./prop[@type='x-chapter']").text for tu in tus]
    assert chapters == ["ch1", "ch1", "ch2", "ch2"]

    # Combined Parquet export contains both chapters with intact schema
    pq_res = client.get(f"/api/jobs/{job_id}/export", params={"fmt": "parquet"})
    assert pq_res.status_code == 200
    df = pd.read_parquet(io.BytesIO(pq_res.content))
    assert len(df) == 4
    assert list(df["chapter_label"]) == ["ch1", "ch1", "ch2", "ch2"]


def test_cancel_running_job(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path, delay_sec=0.25)

    files = [
        ("src_files", ("ch01_en.txt", b"[A1] First chapter.", "text/plain")),
        ("src_files", ("ch02_en.txt", b"[A2] Second chapter.", "text/plain")),
        ("src_files", ("ch03_en.txt", b"[A3] Third chapter.", "text/plain")),
        ("tgt_files", ("ch01_fa.txt", "[A1] فصل اول.".encode("utf-8"), "text/plain")),
        ("tgt_files", ("ch02_fa.txt", "[A2] فصل دوم.".encode("utf-8"), "text/plain")),
        ("tgt_files", ("ch03_fa.txt", "[A3] فصل سوم.".encode("utf-8"), "text/plain")),
    ]

    res = client.post("/api/jobs", files=files, data={"src_lang": "en", "tgt_lang": "fa"})
    assert res.status_code == 201
    job_id = res.json()["job_id"]

    cancel_res = client.post(f"/api/jobs/{job_id}/cancel")
    assert cancel_res.status_code == 200

    final_job = _wait_for_terminal(client, job_id)
    assert final_job["progress"]["stage"] == "cancelled"