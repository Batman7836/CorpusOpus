from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Protocol

import numpy as np

from app.cache import DiskCache
from app.config import settings

ALIGN_EMBED_VERSION = "labse_exact_v3"

# Backpointer transition codes
_T_START = 0
_T_11 = 1
_T_12 = 2
_T_21 = 3
_T_13 = 4
_T_31 = 5
_T_22 = 6
_T_10 = 7
_T_01 = 8

_CODE_TO_STEP: dict[int, tuple[int, int]] = {
    _T_11: (1, 1),
    _T_12: (1, 2),
    _T_21: (2, 1),
    _T_13: (1, 3),
    _T_31: (3, 1),
    _T_22: (2, 2),
    _T_10: (1, 0),
    _T_01: (0, 1),
}


class EmbedderProtocol(Protocol):
    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class RawAlignment:
    src_text: str
    tgt_text: str
    alignment_type: str
    similarity: float


@dataclass(frozen=True)
class AlignmentParams:
    """Margin-aware, span-weighted DP scoring parameters.

    For each candidate bead (ds, dt), the effective quality combines raw cosine
    similarity with its margin above same-chapter non-translation neighbors:
        q = 0.5 * sim + 0.5 * max(0.0, sim - bg)
    Each matched bead contributes ((ds + dt) / 2) * q - penalty.
    """

    skip_score: float = 0.10
    penalty_12: float = 0.10
    penalty_13: float = 0.22
    penalty_22: float = 0.18
    min_band: int = 100
    band_ratio: float = 0.25
    bg_neighbors: int = 8


def _detect_torch_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


@lru_cache(maxsize=2)
def get_embedder(model_name: str = settings.embedding_model) -> EmbedderProtocol:
    """Load and cache the SentenceTransformer singleton (FP16 on CUDA, FP32 on CPU)."""
    from sentence_transformers import SentenceTransformer

    if model_name == settings.embedding_model:
        from app.model_manager import model_manager

        model_manager.ensure_ready()

    device = _detect_torch_device()
    model = SentenceTransformer(model_name, device=device)
    if device == "cuda":
        model.half()
    return model


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def _sentences_fingerprint(sentences: list[str]) -> str:
    payload = "\x1f".join(sentences).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:32]


def build_window_embeddings(
    sentences: list[str],
    embedder: EmbedderProtocol,
    *,
    model_name: str = settings.embedding_model,
    batch_size: int = settings.embed_batch_size,
    cache: DiskCache | None = None,
    use_cache: bool = True,
    max_window: int = 3,
    exact_windows: bool | None = None,
) -> dict[int, np.ndarray]:
    """Compute (or load from cache) normalized embeddings for 1-, 2-, and 3-sentence windows.

    Uses exact transformer encoding for multi-sentence windows on GPU (and small inputs)
    for maximum alignment accuracy, falling back to log-length NumPy pooling only on
    large CPU-only runs.
    """
    n = len(sentences)
    result: dict[int, np.ndarray] = {}
    if n == 0:
        for k in range(1, max_window + 1):
            result[k] = np.empty((0, 0), dtype=np.float32)
        return result

    if exact_windows is None:
        exact_windows = (_detect_torch_device() == "cuda") or (n <= 250)

    fp = _sentences_fingerprint(sentences)

    if exact_windows:
        for k in range(1, max_window + 1):
            if n < k:
                result[k] = np.empty((0, 0), dtype=np.float32)
                continue

            cache_key = DiskCache.make_key(fp, model_name, ALIGN_EMBED_VERSION, f"exact_w{k}")
            if cache is not None and use_cache:
                cached = cache.get_array("embeddings", cache_key)
                if cached is not None and cached.shape[0] == (n - k + 1):
                    result[k] = cached.astype(np.float32, copy=False)
                    continue

            windows = [" ".join(sentences[i : i + k]) for i in range(n - k + 1)]
            win_batch = batch_size if k == 1 else max(8, batch_size // 2)
            vecs = embedder.encode(
                windows,
                batch_size=win_batch,
                normalize_embeddings=True,
                show_progress_bar=(n >= 50),
            )
            norm_vecs = _l2_normalize(vecs)
            if cache is not None and use_cache:
                cache.set_array("embeddings", cache_key, norm_vecs)
            result[k] = norm_vecs

        return result

    # CPU fast path: encode w1 once and compose w2/w3 via log-length weighted pooling
    cache_key = DiskCache.make_key(fp, model_name, ALIGN_EMBED_VERSION, "pooled_w1")
    w1: np.ndarray | None = None
    if cache is not None and use_cache:
        cached = cache.get_array("embeddings", cache_key)
        if cached is not None and cached.shape[0] == n:
            w1 = cached.astype(np.float32, copy=False)

    if w1 is None:
        vecs = embedder.encode(
            sentences,
            batch_size=min(batch_size, 16),
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        w1 = _l2_normalize(vecs)
        if cache is not None and use_cache:
            cache.set_array("embeddings", cache_key, w1)

    result[1] = w1
    weights = np.log1p(np.array([max(len(s), 1) for s in sentences], dtype=np.float32))[:, None]
    weighted = w1 * weights

    if max_window >= 2:
        result[2] = (
            _l2_normalize(weighted[:-1] + weighted[1:])
            if n >= 2
            else np.empty((0, 0), dtype=np.float32)
        )
    if max_window >= 3:
        result[3] = (
            _l2_normalize(weighted[:-2] + weighted[1:-1] + weighted[2:])
            if n >= 3
            else np.empty((0, 0), dtype=np.float32)
        )

    return result


def compute_pair_similarity(
    src_text: str,
    tgt_text: str,
    embedder: EmbedderProtocol | None = None,
    model_name: str = settings.embedding_model,
) -> float:
    """Compute LaBSE cosine similarity for a single pair (used by UI edit/merge actions)."""
    src_clean = src_text.strip()
    tgt_clean = tgt_text.strip()
    if not src_clean or not tgt_clean:
        return 0.0

    enc = embedder or get_embedder(model_name)
    vecs = _l2_normalize(
        enc.encode(
            [src_clean, tgt_clean],
            batch_size=2,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    )
    return float(np.clip(vecs[0] @ vecs[1], -1.0, 1.0))


def _compute_background_baselines(
    src1: np.ndarray,
    tgt1: np.ndarray,
    k: int = 8,
    max_sample: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate per-sentence same-chapter background similarity (2nd..K+1 highest neighbors)."""
    m = src1.shape[0]
    n = tgt1.shape[0]
    if m < 4 or n < 4:
        return np.zeros(m, dtype=np.float32), np.zeros(n, dtype=np.float32)

    tgt_idx = np.linspace(0, n - 1, min(n, max_sample), dtype=int)
    src_idx = np.linspace(0, m - 1, min(m, max_sample), dtype=int)

    s_sims = np.clip(src1 @ tgt1[tgt_idx].T, 0.0, 1.0)
    k_s = min(k, s_sims.shape[1] - 1)
    if k_s >= 1:
        part_s = np.partition(s_sims, s_sims.shape[1] - (k_s + 1), axis=1)[:, -(k_s + 1) :]
        part_s.sort(axis=1)
        bg_src = part_s[:, :-1].mean(axis=1).astype(np.float32)
    else:
        bg_src = np.zeros(m, dtype=np.float32)

    t_sims = np.clip(tgt1 @ src1[src_idx].T, 0.0, 1.0)
    k_t = min(k, t_sims.shape[1] - 1)
    if k_t >= 1:
        part_t = np.partition(t_sims, t_sims.shape[1] - (k_t + 1), axis=1)[:, -(k_t + 1) :]
        part_t.sort(axis=1)
        bg_tgt = part_t[:, :-1].mean(axis=1).astype(np.float32)
    else:
        bg_tgt = np.zeros(n, dtype=np.float32)

    return bg_src, bg_tgt


def _window_means(arr: np.ndarray, width: int) -> np.ndarray:
    if arr.size < width:
        return np.empty(0, dtype=np.float32)
    if width == 1:
        return arr
    csum = np.concatenate(([0.0], np.cumsum(arr, dtype=np.float64)))
    return ((csum[width:] - csum[:-width]) / float(width)).astype(np.float32)


def _quality_score(raw_sim: np.ndarray, bg_s: float, bg_t: np.ndarray) -> np.ndarray:
    bg = 0.5 * (bg_s + bg_t)
    margin = np.maximum(0.0, raw_sim - bg)
    return 0.5 * raw_sim + 0.5 * margin


def banded_dp_align(
    src_sents: list[str],
    tgt_sents: list[str],
    src_embs: dict[int, np.ndarray],
    tgt_embs: dict[int, np.ndarray],
    params: AlignmentParams | None = None,
) -> list[RawAlignment]:
    """Run margin-normalized banded DP over 1..3-gram embeddings (supports 1:1, 1:2, 2:1, 1:3, 3:1, 2:2, 1:0, 0:1)."""
    cfg = params or AlignmentParams()
    m = len(src_sents)
    n = len(tgt_sents)

    if m == 0 and n == 0:
        return []
    if m == 0:
        return [RawAlignment("", t, "0:1", 0.0) for t in tgt_sents]
    if n == 0:
        return [RawAlignment(s, "", "1:0", 0.0) for s in src_sents]

    band = max(cfg.min_band, int(max(m, n) * cfg.band_ratio) + abs(m - n) + 20)
    band = min(band, n)

    neg_inf = -1e18
    skip = cfg.skip_score
    pen_12 = cfg.penalty_12
    pen_13 = cfg.penalty_13
    pen_22 = cfg.penalty_22

    src1 = src_embs[1]
    src2 = src_embs.get(2)
    src3 = src_embs.get(3)
    tgt1 = tgt_embs[1]
    tgt2 = tgt_embs.get(2)
    tgt3 = tgt_embs.get(3)

    bg_s1, bg_t1 = _compute_background_baselines(src1, tgt1, k=cfg.bg_neighbors)
    bg_s2 = _window_means(bg_s1, 2)
    bg_s3 = _window_means(bg_s1, 3)
    bg_t2 = _window_means(bg_t1, 2)
    bg_t3 = _window_means(bg_t1, 3)

    j_los: list[int] = [0] * (m + 1)
    j_his: list[int] = [0] * (m + 1)
    dp_rows: list[np.ndarray] = []
    bp_rows: list[np.ndarray] = []

    j_hi_0 = min(n, band)
    j_los[0] = 0
    j_his[0] = j_hi_0
    row0_dp = np.arange(j_hi_0 + 1, dtype=np.float64) * skip
    row0_bp = np.full(j_hi_0 + 1, _T_01, dtype=np.int8)
    row0_bp[0] = _T_START
    dp_rows.append(row0_dp)
    bp_rows.append(row0_bp)

    for i in range(1, m + 1):
        center = round(i * n / m)
        j_lo = max(0, center - band)
        j_hi = min(n, center + band)
        j_los[i] = j_lo
        j_his[i] = j_hi
        width = j_hi - j_lo + 1

        cur_dp = np.full(width, neg_inf, dtype=np.float64)
        cur_bp = np.zeros(width, dtype=np.int8)

        j1_start = max(1, j_lo)
        if j1_start <= j_hi:
            raw_11 = np.clip(tgt1[j1_start - 1 : j_hi] @ src1[i - 1], 0.0, 1.0)
            row_11 = _quality_score(raw_11, float(bg_s1[i - 1]), bg_t1[j1_start - 1 : j_hi])
        else:
            row_11 = None

        j2_start = max(2, j_lo)
        if tgt2 is not None and n >= 2 and j2_start <= j_hi:
            raw_12 = np.clip(tgt2[j2_start - 2 : j_hi - 1] @ src1[i - 1], 0.0, 1.0)
            row_12 = _quality_score(raw_12, float(bg_s1[i - 1]), bg_t2[j2_start - 2 : j_hi - 1])
        else:
            row_12 = None

        if i >= 2 and src2 is not None and m >= 2 and j1_start <= j_hi:
            raw_21 = np.clip(tgt1[j1_start - 1 : j_hi] @ src2[i - 2], 0.0, 1.0)
            row_21 = _quality_score(raw_21, float(bg_s2[i - 2]), bg_t1[j1_start - 1 : j_hi])
        else:
            row_21 = None

        if (
            i >= 2
            and src2 is not None
            and tgt2 is not None
            and m >= 2
            and n >= 2
            and j2_start <= j_hi
        ):
            raw_22 = np.clip(tgt2[j2_start - 2 : j_hi - 1] @ src2[i - 2], 0.0, 1.0)
            row_22 = _quality_score(raw_22, float(bg_s2[i - 2]), bg_t2[j2_start - 2 : j_hi - 1])
        else:
            row_22 = None

        j3_start = max(3, j_lo)
        if tgt3 is not None and n >= 3 and j3_start <= j_hi:
            raw_13 = np.clip(tgt3[j3_start - 3 : j_hi - 2] @ src1[i - 1], 0.0, 1.0)
            row_13 = _quality_score(raw_13, float(bg_s1[i - 1]), bg_t3[j3_start - 3 : j_hi - 2])
        else:
            row_13 = None

        if i >= 3 and src3 is not None and m >= 3 and j1_start <= j_hi:
            raw_31 = np.clip(tgt1[j1_start - 1 : j_hi] @ src3[i - 3], 0.0, 1.0)
            row_31 = _quality_score(raw_31, float(bg_s3[i - 3]), bg_t1[j1_start - 1 : j_hi])
        else:
            row_31 = None

        dp_m1 = dp_rows[i - 1]
        lo_m1, hi_m1 = j_los[i - 1], j_his[i - 1]

        dp_m2 = dp_rows[i - 2] if i >= 2 else None
        lo_m2, hi_m2 = (j_los[i - 2], j_his[i - 2]) if i >= 2 else (0, -1)

        dp_m3 = dp_rows[i - 3] if i >= 3 else None
        lo_m3, hi_m3 = (j_los[i - 3], j_his[i - 3]) if i >= 3 else (0, -1)

        for idx, j in enumerate(range(j_lo, j_hi + 1)):
            best_score = neg_inf
            best_code = _T_START

            if lo_m1 <= j <= hi_m1:
                cand = float(dp_m1[j - lo_m1]) + skip
                if cand > best_score:
                    best_score = cand
                    best_code = _T_10

            if idx > 0:
                cand = float(cur_dp[idx - 1]) + skip
                if cand > best_score:
                    best_score = cand
                    best_code = _T_01

            if row_11 is not None and j >= 1 and lo_m1 <= j - 1 <= hi_m1:
                cand = float(dp_m1[j - 1 - lo_m1]) + float(row_11[j - j1_start])
                if cand > best_score:
                    best_score = cand
                    best_code = _T_11

            if row_12 is not None and j >= 2 and lo_m1 <= j - 2 <= hi_m1:
                cand = float(dp_m1[j - 2 - lo_m1]) + 1.5 * float(row_12[j - j2_start]) - pen_12
                if cand > best_score:
                    best_score = cand
                    best_code = _T_12

            if row_21 is not None and dp_m2 is not None and j >= 1 and lo_m2 <= j - 1 <= hi_m2:
                cand = float(dp_m2[j - 1 - lo_m2]) + 1.5 * float(row_21[j - j1_start]) - pen_12
                if cand > best_score:
                    best_score = cand
                    best_code = _T_21

            if row_22 is not None and dp_m2 is not None and j >= 2 and lo_m2 <= j - 2 <= hi_m2:
                cand = float(dp_m2[j - 2 - lo_m2]) + 2.0 * float(row_22[j - j2_start]) - pen_22
                if cand > best_score:
                    best_score = cand
                    best_code = _T_22

            if row_13 is not None and j >= 3 and lo_m1 <= j - 3 <= hi_m1:
                cand = float(dp_m1[j - 3 - lo_m1]) + 2.0 * float(row_13[j - j3_start]) - pen_13
                if cand > best_score:
                    best_score = cand
                    best_code = _T_13

            if row_31 is not None and dp_m3 is not None and j >= 1 and lo_m3 <= j - 1 <= hi_m3:
                cand = float(dp_m3[j - 1 - lo_m3]) + 2.0 * float(row_31[j - j1_start]) - pen_13
                if cand > best_score:
                    best_score = cand
                    best_code = _T_31

            cur_dp[idx] = best_score
            cur_bp[idx] = best_code

        dp_rows.append(cur_dp)
        bp_rows.append(cur_bp)

    aligned: list[RawAlignment] = []
    i, j = m, n
    while i > 0 or j > 0:
        code = int(bp_rows[i][j - j_los[i]])
        if code not in _CODE_TO_STEP:
            raise RuntimeError(f"DP backtracking stalled at state ({i}, {j}) with code {code}.")
        ds, dt = _CODE_TO_STEP[code]

        src_chunk = " ".join(src_sents[i - ds : i]) if ds > 0 else ""
        tgt_chunk = " ".join(tgt_sents[j - dt : j]) if dt > 0 else ""

        if ds > 0 and dt > 0:
            sim = float(np.clip(src_embs[ds][i - ds] @ tgt_embs[dt][j - dt], -1.0, 1.0))
        else:
            sim = 0.0

        aligned.append(
            RawAlignment(
                src_text=src_chunk,
                tgt_text=tgt_chunk,
                alignment_type=f"{ds}:{dt}",
                similarity=round(sim, 4),
            )
        )
        i -= ds
        j -= dt

    aligned.reverse()
    return aligned


def align_sentences(
    src_sents: list[str],
    tgt_sents: list[str],
    *,
    embedder: EmbedderProtocol | None = None,
    model_name: str = settings.embedding_model,
    batch_size: int = settings.embed_batch_size,
    cache: DiskCache | None = None,
    use_cache: bool = True,
    params: AlignmentParams | None = None,
    progress_cb: Callable[[str, float], None] | None = None,
) -> list[RawAlignment]:
    """End-to-end neural sentence alignment using cached LaBSE windows + margin-aware banded DP."""
    if not src_sents and not tgt_sents:
        return []

    enc = embedder or get_embedder(model_name)

    if progress_cb:
        progress_cb(f"Encoding {len(src_sents)} source sentences (1-3 sentence windows)...", 0.25)
    src_embs = build_window_embeddings(
        src_sents,
        enc,
        model_name=model_name,
        batch_size=batch_size,
        cache=cache,
        use_cache=use_cache,
    )

    if progress_cb:
        progress_cb(f"Encoding {len(tgt_sents)} target sentences (1-3 sentence windows)...", 0.65)
    tgt_embs = build_window_embeddings(
        tgt_sents,
        enc,
        model_name=model_name,
        batch_size=batch_size,
        cache=cache,
        use_cache=use_cache,
    )

    if progress_cb:
        progress_cb("Solving optimal sentence alignment via margin-aware banded DP...", 0.90)
    return banded_dp_align(src_sents, tgt_sents, src_embs, tgt_embs, params=params)