from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Coordinate = Annotated[float, Field(ge=0, le=1)]
Point = tuple[Coordinate, Coordinate]
CLASSES = ("car", "bus", "truck", "motorcycle")


class CountingLine(BaseModel):
    name: str = Field(default="main", min_length=1, max_length=48)
    start: Point = (0.1, 0.65)
    end: Point = (0.9, 0.65)

    @model_validator(mode="after")
    def distinct_points(self) -> "CountingLine":
        if self.start == self.end:
            raise ValueError("Counting line endpoints must differ")
        return self


class AnalysisConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str = Field(default="yolo11n", pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    tracker: Literal["bytetrack", "botsort"] = "bytetrack"
    enhancement: Literal["raw", "equalize", "clahe", "gamma"] = "raw"
    confidence: float = Field(default=0.25, gt=0, le=1)
    imgsz: int = Field(default=640, ge=160, le=1280, multiple_of=32)
    gamma: float = Field(default=0.6, ge=0.1, le=5)
    clip_limit: float = Field(default=2, gt=0, le=10)
    track_high_thresh: float = Field(default=0.25, gt=0, le=1)
    track_low_thresh: float = Field(default=0.1, gt=0, le=1)
    new_track_thresh: float = Field(default=0.25, gt=0, le=1)
    match_thresh: float = Field(default=0.8, gt=0, le=1)
    track_buffer: int = Field(default=30, ge=1, le=300)
    motion_compensation: bool = False
    anchor: Literal["bottom", "center"] = "bottom"
    hysteresis_px: float = Field(default=5, ge=0, le=100)
    max_gap_seconds: float = Field(default=1, gt=0, le=10)
    interval_seconds: int = Field(default=10, ge=1, le=3600)
    frame_stride: int = Field(default=1, ge=1, le=10)
    batch: int = Field(default=1, ge=1, le=16)
    lines: list[CountingLine] = Field(default_factory=lambda: [CountingLine()], max_length=8)
    roi: tuple[Coordinate, Coordinate, Coordinate, Coordinate] = (0.1, 0.35, 0.9, 0.95)

    @model_validator(mode="after")
    def coherent(self) -> "AnalysisConfig":
        x1, y1, x2, y2 = self.roi
        if x1 >= x2 or y1 >= y2:
            raise ValueError("ROI needs positive width and height")
        if len({line.name for line in self.lines}) != len(self.lines):
            raise ValueError("Counting line names must be unique")
        if self.track_low_thresh >= self.track_high_thresh:
            raise ValueError("Track high threshold must exceed its low threshold")
        if self.motion_compensation and self.tracker != "botsort":
            raise ValueError("Motion compensation requires the BoT-SORT tracker")
        return self
