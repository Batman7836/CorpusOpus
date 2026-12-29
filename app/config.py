import os
import sys
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent.parent


def _default_data_dir() -> Path:
    if getattr(sys, "frozen", False):
        local_app_data = os.environ.get("LOCALAPPDATA")
        root = Path(local_app_data) if local_app_data else Path.home()
        return root / "CorpusBuilder" / "data"
    return Path(__file__).resolve().parent.parent / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CORPUS_",
        env_file=".env",
        extra="ignore",
    )

    # Paths
    base_dir: Path = _default_base_dir()
    data_dir: Path = _default_data_dir()

    # Models ("rules" is deterministic and most accurate for punctuated EN/FA books)
    default_sat_model: str = "rules"
    embedding_model: str = "sentence-transformers/LaBSE"
    embed_batch_size: int = 32

    # Alignment & Triage Defaults (calibrated for literary EN <-> FA LaBSE scores)
    chapter_match_floor: float = 0.45
    accept_threshold: float = 0.62
    review_threshold: float = 0.42
    min_length_ratio: float = 0.28
    max_length_ratio: float = 3.20

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def output_dir(self) -> Path:
        return self.data_dir / "outputs"

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def static_dir(self) -> Path:
        return self.base_dir / "static"

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.cache_dir,
            self.upload_dir,
            self.output_dir,
            self.jobs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()