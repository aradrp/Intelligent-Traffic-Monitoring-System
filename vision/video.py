"""Decode presentation timestamps with PyAV, process BGR frames, encode browser-compatible video."""

import csv
import json
import math
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from dataclasses import asdict
from fractions import Fraction
from itertools import chain, islice
from pathlib import Path
from time import perf_counter

import av
import cv2
import numpy as np
from av.container import InputContainer

from vision.analytics import TrafficAnalytics
from vision.config import CLASSES, AnalysisConfig
from vision.detect import Detector
from vision.enhance import Enhancer
from vision.track import Track, Tracker

Progress = Callable[[float], None]
MEDIA_TIME_BASE = Fraction(1, 90_000)


def decode(container: InputContainer, stride: int, fps: float, max_duration: float,
           max_pixels: int) -> Iterator[tuple[int, float, np.ndarray]]:
    stream = container.streams.video[0]
    origin = previous = None
    for index, frame in enumerate(container.decode(stream)):
        if frame.time is not None and math.isfinite(frame.time):
            if origin is None:
                origin = frame.time - index / fps
            timestamp = frame.time - origin
        else:
            timestamp = index / fps
        if previous is not None and timestamp <= previous:
            timestamp = previous + 1 / fps
        previous = timestamp
        if timestamp > max_duration or frame.width * frame.height > max_pixels:
            raise ValueError("Decoded media exceeds processing limits")
        if index % stride == 0:
            yield index, timestamp, frame.to_ndarray(format="bgr24")


def draw(image: np.ndarray, tracks: list[Track], analytics: TrafficAnalytics, trails: dict) -> None:
    for start, end in analytics.lines.values():
        cv2.line(image, tuple(map(int, start)), tuple(map(int, end)), (50, 211, 251), 2, cv2.LINE_AA)
    x1, y1, x2, y2 = map(int, analytics.roi)
    cv2.rectangle(image, (x1, y1), (x2, y2), (170, 110, 70), 1)
    palette = [(75, 220, 170), (230, 160, 90), (90, 180, 240), (180, 110, 230)]
    for track in tracks:
        x1, y1, x2, y2 = map(int, track.box)
        color = palette[track.category]
        trails[track.id].append(((x1 + x2) // 2, y2))
        if len(trails[track.id]) > 1:
            cv2.polylines(image, [np.array(trails[track.id], dtype=np.int32)], False, color, 1)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, f"#{track.id} {CLASSES[track.category]} {track.score:.2f}",
                    (max(x1, 0), max(y1 - 5, 13)), cv2.FONT_HERSHEY_SIMPLEX, .43, color, 1, cv2.LINE_AA)
    cv2.putText(image, f"Crossings: {len(analytics.events)}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                .6, (50, 211, 251), 2, cv2.LINE_AA)


def process_video(source: Path, output: Path, config: AnalysisConfig, weights: str | Path,
                  device: str = "auto", progress: Progress | None = None,
                  detector: Detector | None = None, max_duration: float = 1800,
                  max_pixels: int = 8_294_400) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    profile: dict[str, float] = defaultdict(float)
    detector = detector if detector is not None else Detector(weights, device, half=True)
    enhancer = Enhancer(config.enhancement, config.gamma, config.clip_limit)
    processed = 0
    last_s = 0.0
    trails: dict = defaultdict(lambda: deque(maxlen=25))
    confirmed: set[int] = set()
    with av.open(str(source)) as reader:
        if not reader.streams.video:
            raise ValueError("Input contains no video stream")
        stream = reader.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate or 30)
        if not 0 < fps <= 1000:
            fps = 30
        frames = decode(reader, config.frame_stride, fps, max_duration, max_pixels)
        step = perf_counter()
        first = next(frames, None)
        profile["decode"] += perf_counter() - step
        if first is None:
            raise ValueError("Input contains no decodable video frames")
        frames = chain([first], frames)
        h, w = first[2].shape[:2]
        analytics = TrafficAnalytics(config, (w, h))
        tracker = Tracker(config, fps / config.frame_stride)
        declared_duration = (float(stream.duration * stream.time_base)
                             if stream.duration is not None and stream.time_base else 0.0)
        with av.open(str(output / "annotated.mp4"), "w", options={"movflags": "+faststart"}) as writer, \
                (output / "tracks.jsonl").open("w", encoding="utf-8") as track_file:
            codec = writer.add_stream("libx264", rate=Fraction(fps / config.frame_stride).limit_denominator(1001))
            codec.width, codec.height = w + w % 2, h + h % 2
            codec.pix_fmt = "yuv420p"
            codec.options = {"preset": "veryfast", "crf": "22"}
            codec.codec_context.time_base = MEDIA_TIME_BASE
            while True:
                step = perf_counter()
                chunk = list(islice(frames, config.batch))
                profile["decode"] += perf_counter() - step
                if not chunk:
                    break
                step = perf_counter()
                enhanced = [enhancer(item[2]) for item in chunk]
                profile["enhance"] += perf_counter() - step
                step = perf_counter()
                threshold = min(config.confidence, config.track_low_thresh)
                detections = detector.predict(enhanced, threshold, config.imgsz)
                profile["detect"] += perf_counter() - step
                for (index, timestamp, image), rows in zip(chunk, detections, strict=True):
                    if image.shape[:2] != (h, w):
                        raise ValueError("Input changes resolution during the video")
                    step = perf_counter()
                    tracks = tracker.update(rows, image)
                    # A vehicle needs one confident box. Later low-score boxes recovered by the tracker
                    # still belong to it and must reach the counter, or its crossing is lost.
                    confirmed.update(track.id for track in tracks if track.score >= config.confidence)
                    tracks = [track for track in tracks if track.id in confirmed]
                    analytics.observe(tracks, timestamp, int(np.sum(rows[:, 4] >= config.confidence)))
                    track_file.write(json.dumps({"frame": index, "timestamp": timestamp,
                                                 "tracks": [asdict(t) for t in tracks]}) + "\n")
                    profile["tracking_and_analytics"] += perf_counter() - step
                    step = perf_counter()
                    draw(image, tracks, analytics, trails)
                    padded = cv2.copyMakeBorder(image, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT)
                    frame = av.VideoFrame.from_ndarray(padded.astype(np.uint8, copy=False), format="bgr24")
                    frame.pts, frame.time_base = round(timestamp / MEDIA_TIME_BASE), MEDIA_TIME_BASE
                    for packet in codec.encode(frame):
                        writer.mux(packet)
                    profile["render_encode"] += perf_counter() - step
                    processed += 1
                    last_s = timestamp
                if progress:
                    progress(min(.98, last_s / declared_duration) if declared_duration > 0 else 0.0)
            step = perf_counter()
            for packet in codec.encode():
                writer.mux(packet)
            profile["render_encode"] += perf_counter() - step
    seconds = perf_counter() - started
    full = analytics.result(last_s + config.frame_stride / fps)
    events, tracks = full.pop("events"), full.pop("tracks")
    full.update(processed_frames=processed, input_fps=fps, processing_seconds=seconds,
                processing_fps=processed / seconds, stage_seconds=dict(profile))
    (output / "summary.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    _csv(output / "crossings.csv", events, ["track_id", "category", "line", "direction", "timestamp"])
    _csv(output / "vehicles.csv", tracks, ["track_id", "first_s", "last_s", "category"])
    return full


def _csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
