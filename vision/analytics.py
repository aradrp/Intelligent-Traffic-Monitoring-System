from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from math import hypot

from vision.config import CLASSES, AnalysisConfig
from vision.track import Track

Pixel = tuple[float, float]


@dataclass(frozen=True)
class Crossing:
    track_id: int
    category: str
    line: str
    direction: str
    timestamp: float


def signed_distance(point: Pixel, start: Pixel, end: Pixel) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    return (dx * (point[1] - start[1]) - dy * (point[0] - start[0])) / hypot(dx, dy)


class TrafficAnalytics:
    def __init__(self, config: AnalysisConfig, size: tuple[int, int]):
        self.config = config
        w, h = size
        self.lines = {line.name: ((line.start[0] * w, line.start[1] * h),
                                 (line.end[0] * w, line.end[1] * h)) for line in config.lines}
        self.roi = tuple(v * scale for v, scale in zip(config.roi, (w, h, w, h)))
        self.stable: dict[tuple[int, str], tuple[Pixel, float, float]] = {}
        self.counted: set[tuple[int, str, str]] = set()
        self.tracks: dict[int, dict] = {}
        self.events: list[Crossing] = []
        self.detected = 0
        self.samples: dict[int, list[tuple[float, int]]] = defaultdict(list)

    def observe(self, tracks: list[Track], timestamp: float, detections: int) -> None:
        self.detected += detections
        rx1, ry1, rx2, ry2 = self.roi
        # A clipped union of image-space bounding boxes avoids double-counting overlaps.
        covers, present = [], 0
        for track in tracks:
            x1, y1, x2, y2 = track.box
            anchor = ((x1 + x2) / 2, y2 if self.config.anchor == "bottom" else (y1 + y2) / 2)
            present += int(rx1 <= anchor[0] <= rx2 and ry1 <= anchor[1] <= ry2)
            ix1, iy1, ix2, iy2 = max(rx1, x1), max(ry1, y1), min(rx2, x2), min(ry2, y2)
            if ix2 > ix1 and iy2 > iy1:
                covers.append((ix1, iy1, ix2, iy2))
            history = self.tracks.setdefault(track.id, {
                "track_id": track.id, "first_s": timestamp, "last_s": timestamp, "votes": Counter(),
            })
            history["last_s"] = timestamp
            history["votes"][CLASSES[track.category]] += 1
            for name, (start, end) in self.lines.items():
                self._cross(track.id, anchor, timestamp, name, start, end)
        occupancy = rectangle_union(covers) * 100 / ((rx2 - rx1) * (ry2 - ry1))
        self.samples[int(timestamp // self.config.interval_seconds)].append((occupancy, present))

    def _cross(self, track_id: int, anchor: Pixel, timestamp: float,
               name: str, start: Pixel, end: Pixel) -> None:
        distance = signed_distance(anchor, start, end)
        key = (track_id, name)
        if abs(distance) <= self.config.hysteresis_px:
            return
        previous = self.stable.get(key)
        self.stable[key] = (anchor, distance, timestamp)
        if previous is None:
            return
        point, old_distance, old_time = previous
        if old_distance * distance >= 0 or timestamp - old_time > self.config.max_gap_seconds:
            return
        portion = old_distance / (old_distance - distance)
        crossing = tuple(a + portion * (b - a) for a, b in zip(point, anchor))
        dx, dy = end[0] - start[0], end[1] - start[1]
        along = ((crossing[0] - start[0]) * dx + (crossing[1] - start[1]) * dy) / (dx * dx + dy * dy)
        direction = "negative_to_positive" if distance > 0 else "positive_to_negative"
        count_key = (track_id, name, direction)
        if 0 <= along <= 1 and count_key not in self.counted:
            self.counted.add(count_key)
            self.events.append(Crossing(track_id, self.tracks[track_id]["votes"].most_common(1)[0][0],
                                        name, direction, old_time + portion * (timestamp - old_time)))

    def result(self, duration_s: float) -> dict:
        events = [
            asdict(event) | {"category": self.tracks[event.track_id]["votes"].most_common(1)[0][0]}
            for event in sorted(self.events, key=lambda event: event.timestamp)
        ]
        interval = self.config.interval_seconds
        crossings = Counter(int(event["timestamp"] // interval) for event in events)
        timeseries = []
        for bucket, samples in sorted(self.samples.items()):
            start = bucket * interval
            span = min(interval, duration_s - start)
            timeseries.append({
                "start_s": start,
                "crossings": crossings[bucket],
                "crossings_per_min": crossings[bucket] * 60 / max(span, 1e-6),
                "occupancy_pct": sum(row[0] for row in samples) / len(samples),
                "vehicles_in_roi": sum(row[1] for row in samples) / len(samples),
            })
        return {
            "duration_s": duration_s,
            "detections": self.detected,
            "tracked": len(self.tracks),
            "counted": len(events),
            "by_class": dict(Counter(event["category"] for event in events)),
            "by_direction": dict(Counter(event["direction"] for event in events)),
            "events": events,
            "tracks": [{k: v for k, v in data.items() if k != "votes"}
                       | {"category": data["votes"].most_common(1)[0][0]} for data in self.tracks.values()],
            "timeseries": timeseries,
        }


def rectangle_union(rectangles: list[tuple[float, float, float, float]]) -> float:
    xs = sorted({x for left, _, right, _ in rectangles for x in (left, right)})
    area = 0.0
    for left, right in zip(xs, xs[1:]):
        intervals = sorted((top, bottom) for x1, top, x2, bottom in rectangles if x1 <= left < x2)
        covered, end = 0.0, float("-inf")
        for top, bottom in intervals:
            if bottom > end:
                covered += bottom - max(end, top)
                end = bottom
        area += (right - left) * covered
    return area
