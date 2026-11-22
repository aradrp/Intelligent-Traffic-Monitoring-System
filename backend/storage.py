import re
from pathlib import Path

import av

from backend.config import Settings

INPUTS = {
    ".mp4": {"mov", "mp4"}, ".mov": {"mov"}, ".m4v": {"mov", "mp4"},
    ".avi": {"avi"}, ".mkv": {"matroska"}, ".webm": {"webm"},
}
ARTIFACTS = {"annotated.mp4": "video/mp4", "tracks.jsonl": "application/x-ndjson",
             "crossings.csv": "text/csv", "vehicles.csv": "text/csv", "summary.json": "application/json"}
MODELS = {"yolo11n": ("YOLO11n · COCO pretrained", "yolo11n.pt"),
          "traffic-yolo11n": ("YOLO11n · BDD100K pilot fine-tuned", "traffic-yolo11n.pt")}


def display_name(name: str) -> str:
    return re.sub(r"[\x00-\x1f\x7f]", "", name.replace("\\", "/").split("/")[-1])[:255] or "traffic-video"


def source_path(cfg: Settings, key: str, extension: str) -> Path:
    return cfg.storage / "uploads" / f"{key}{extension}"


def result_path(cfg: Settings, key: str) -> Path:
    return cfg.storage / "jobs" / key


def probe(path: Path, extension: str, cfg: Settings) -> tuple[int, int, float | None]:
    container_format = "mov" if "mov" in INPUTS[extension] else "avi" if extension == ".avi" else "matroska"
    with av.open(str(path), format=container_format, options={"protocol_whitelist": "file,pipe"}) as container:
        if not INPUTS[extension].intersection(container.format.name.split(",")):
            raise ValueError("Video container does not match the file extension")
        if not container.streams.video:
            raise ValueError("File contains no video stream")
        stream = container.streams.video[0]
        if not (0 < stream.width * stream.height <= cfg.max_video_pixels):
            raise ValueError("Video resolution exceeds the configured limit")
        duration = float(container.duration / av.time_base) if container.duration is not None else None
        if duration is not None and not 0 < duration <= cfg.max_video_minutes * 60:
            raise ValueError("Video duration exceeds the configured limit or is invalid")
        frame = next(container.decode(stream), None)
        if frame is None:
            raise ValueError("No decodable video frame")
        if not (0 < frame.width * frame.height <= cfg.max_video_pixels):
            raise ValueError("Decoded video resolution exceeds the configured limit")
        return frame.width, frame.height, duration
    raise ValueError("Video could not be opened")
