from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Parking Vision Demo"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/parking_demo"
    plate_model_path: str = "weights/license_plate_yolo11.pt"
    sample_interval_seconds: float = 0.35
    min_confirmations: int = 3
    event_cooldown_seconds: int = 30
    max_history_rows: int = 20

    @property
    def upload_dir(self) -> Path:
        return BASE_DIR / "storage" / "uploads"

    @property
    def processed_dir(self) -> Path:
        return BASE_DIR / "app" / "static" / "processed"

    @property
    def ocr_model_dir(self) -> Path:
        return BASE_DIR / "storage" / "easyocr"

    @property
    def ocr_user_network_dir(self) -> Path:
        return self.ocr_model_dir / "user_network"

    @property
    def model_path(self) -> Path:
        return BASE_DIR / self.plate_model_path


@lru_cache
def get_settings() -> Settings:
    return Settings()
