from pathlib import Path
import numpy as np
from app.cache import DiskCache
from app.models import ChapterInput
from app.stages.load import load_chapter


def test_load_chapter_and_cache_roundtrip(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path / "cache")

    sample = tmp_path / "ch01_fa.txt"
    sample.write_text("من مي \u200c خواهم كتاب را بخوانم.\n\nصفحه ١٢ تمام شد.", encoding="utf-8")

    chapter = load_chapter(sample, lang="fa")
    assert chapter.paragraphs == ["من می‌خواهم کتاب را بخوانم.", "صفحه ۱۲ تمام شد."]

    key = cache.make_key(chapter.sha256, "load_v1")
    cache.set_model("chapters", key, chapter)
    assert cache.get_model("chapters", key, ChapterInput) == chapter

    arr = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
    cache.set_array("embeddings", key, arr)
    loaded_arr = cache.get_array("embeddings", key)
    assert loaded_arr is not None and np.allclose(loaded_arr, arr)