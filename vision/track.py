from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker

from vision.config import AnalysisConfig


@dataclass(frozen=True)
class Track:
    id: int
    box: tuple[float, float, float, float]
    score: float
    category: int


class Tracker:
    def __init__(self, config: AnalysisConfig, fps: float):
        args = SimpleNamespace(
            track_high_thresh=config.track_high_thresh,
            track_low_thresh=config.track_low_thresh,
            new_track_thresh=config.new_track_thresh,
            match_thresh=config.match_thresh,
            track_buffer=config.track_buffer,
            fuse_score=True,
            gmc_method="sparseOptFlow" if config.motion_compensation else "none",
            with_reid=False,
            proximity_thresh=0.5,
            appearance_thresh=0.8,
            model="auto",
        )
        cls = BOTSORT if config.tracker == "botsort" else BYTETracker
        self.tracker = cls(args, frame_rate=max(1, round(fps)))

    def update(self, rows: np.ndarray, frame: np.ndarray) -> list[Track]:
        results = self.tracker.update(Boxes(rows, frame.shape[:2]), frame)
        return [
            Track(int(row[4]), (float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                  float(row[5]), int(row[6]))
            for row in results
        ]
