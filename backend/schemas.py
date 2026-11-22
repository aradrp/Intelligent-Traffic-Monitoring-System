from datetime import datetime

from pydantic import BaseModel, ConfigDict

from vision.config import AnalysisConfig


class VideoOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    name: str
    size_bytes: int
    duration_s: float | None
    width: int
    height: int


class NewJob(BaseModel):
    video_id: str
    config: AnalysisConfig = AnalysisConfig()


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    video_id: str
    model_key: str
    config: AnalysisConfig
    state: str
    progress: float
    attempts: int
    error: str | None
    created_at: datetime
    updated_at: datetime


class ModelOut(BaseModel):
    key: str
    name: str
    available: bool
