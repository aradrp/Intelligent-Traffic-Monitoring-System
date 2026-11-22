from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="TRAFFIC_", extra="ignore")
    database_url: str = "sqlite:///runtime/traffic.sqlite"
    storage: Path = Path("runtime/storage")
    weights_dir: Path = Path("weights")
    research_dir: Path = Path("research/results")
    device: str = "auto"
    cors: str = "http://localhost:5173,http://127.0.0.1:5173"
    max_upload_mb: int = Field(default=250, ge=1)
    max_video_minutes: int = Field(default=30, ge=1)
    max_video_pixels: int = Field(default=8_294_400, ge=1024)
    retention_days: int = Field(default=14, ge=1)
    worker_attempts: int = Field(default=2, ge=1, le=10)


@lru_cache
def settings() -> Settings:
    return Settings()
