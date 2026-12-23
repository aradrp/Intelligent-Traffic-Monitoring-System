from fractions import Fraction

import av
import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from vision.analytics import TrafficAnalytics, rectangle_union
from vision.config import AnalysisConfig, CountingLine
from vision.enhance import Enhancer
from vision.track import Track, Tracker
from vision.video import process_video


@pytest.mark.parametrize("method", ["raw", "equalize", "clahe", "gamma"])
def test_enhancement_preserves_shape_type_and_original(method):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, 32:] = 40
    original = image.copy()
    enhanced = Enhancer(method)(image)
    np.testing.assert_array_equal(image, original)
    assert enhanced.shape == image.shape
    assert enhanced.dtype == np.uint8
    assert (enhanced is image) == (method == "raw")
    if method == "gamma":
        assert enhanced[20, 40].mean() > image[20, 40].mean()


def test_settings_validate_line_region_threshold_and_resolution():
    with pytest.raises(ValidationError):
        CountingLine(start=(0.2, 0.2), end=(0.2, 0.2))
    with pytest.raises(ValidationError):
        AnalysisConfig(imgsz=641)
    with pytest.raises(ValidationError):
        AnalysisConfig(track_low_thresh=0.4)
    with pytest.raises(ValidationError):
        AnalysisConfig(roi=(0, 0, 0, 0.5))


def test_crossing_hysteresis_direction_identity_and_segment():
    config = AnalysisConfig(hysteresis_px=3, lines=[CountingLine(start=(.2, .5), end=(.8, .5))])
    analytics = TrafficAnalytics(config, (100, 100))

    def observe(identity, x, bottom, t):
        analytics.observe([Track(identity, (x-2, bottom-5, x+2, bottom), .9, 0)], t, 1)

    for idx, bottom in enumerate([40, 49, 51, 60, 40, 60]):
        observe(1, 50, bottom, idx * .1)
    observe(2, 5, 40, .7)
    observe(2, 5, 60, .8)
    observe(3, 50, 40, 1)
    observe(3, 50, 60, 3)
    observe(4, 50, 50, 3.1)
    observe(4, 50, 60, 3.2)
    result = analytics.result(4)
    assert result["counted"] == 2
    assert result["tracked"] == 4
    assert result["by_class"] == {"car": 2}
    assert result["by_direction"] == {"negative_to_positive": 1, "positive_to_negative": 1}
    assert result["events"][0]["timestamp"] == pytest.approx(.15)


def test_union_and_interval_aggregation():
    assert rectangle_union([(0, 0, 10, 10), (5, 0, 15, 10)]) == 150
    analytics = TrafficAnalytics(AnalysisConfig(roi=(0, 0, 1, 1), interval_seconds=1), (20, 20))
    analytics.observe([Track(1, (0, 0, 10, 10), .9, 0), Track(2, (5, 0, 15, 10), .9, 0)], 0, 2)
    analytics.observe([], .5, 0)
    analytics.observe([], 1, 0)
    summary = analytics.result(2)
    assert summary["detections"] == 2
    assert summary["timeseries"][0]["occupancy_pct"] == 18.75
    assert summary["timeseries"][0]["vehicles_in_roi"] == 1
    assert summary["timeseries"][1]["occupancy_pct"] == 0


@pytest.mark.parametrize("algorithm", ["bytetrack", "botsort"])
def test_tracker_with_overlap_and_interruption(algorithm):
    engine = Tracker(AnalysisConfig(tracker=algorithm), 25)
    frame = np.zeros((96, 96, 3), dtype=np.uint8)
    first = np.array([[8, 10, 48, 42, .91, 0], [37, 10, 77, 42, .8, 0]], dtype=np.float32)
    tracks = engine.update(first, frame)
    assert len({track.id for track in tracks}) == 2
    assert engine.update(np.empty((0, 6), dtype=np.float32), frame) == []
    later = engine.update(first + np.array([1, 0, 1, 0, 0, 0]), frame)
    assert {track.id for track in tracks} == {track.id for track in later}


def test_low_resolution_vfr_timestamp_and_empty_detection(tmp_path):
    source = tmp_path / "input.mp4"
    with av.open(str(source), "w") as container:
        stream = container.add_stream("libx264", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 1000)
        for t in [0, 40, 155, 240, 360]:
            frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), dtype=np.uint8), format="bgr24")
            frame.pts, frame.time_base = t, Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    class EmptyDetector:
        def predict(self, frames, *_):
            return [np.empty((0, 6), dtype=np.float32) for _ in frames]

    out = tmp_path / "results"
    summary = process_video(source, out, AnalysisConfig(imgsz=160, batch=3), "", detector=EmptyDetector())
    assert summary["processed_frames"] == 5
    assert summary["detections"] == summary["counted"] == 0
    with av.open(str(out / "annotated.mp4")) as video:
        timestamps = [frame.time for frame in video.decode(video=0)]
    assert timestamps == pytest.approx([0, .04, .155, .24, .36], abs=.003)


def test_crossing_survives_low_score_frames_recovered_by_tracker(tmp_path):
    """ByteTrack keeps a dim vehicle through its second association. Counting must use those boxes."""
    source = tmp_path / "input.mp4"
    with av.open(str(source), "w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 320, 320, "yuv420p"
        for _ in range(90):
            frame = av.VideoFrame.from_ndarray(np.zeros((320, 320, 3), dtype=np.uint8), format="bgr24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    class DimVehicle:
        """A steady vehicle whose score drops below the 0.25 threshold for 40 frames around the line."""

        index = 0

        def predict(self, frames, *_):
            rows = []
            for _ in frames:
                bottom = 100 + 1.5 * self.index
                score = .15 if 20 <= self.index < 60 else .8
                # A detection that never becomes confident must not create a vehicle.
                rows.append(np.array([[140, bottom - 60, 190, bottom, score, 0],
                                      [10, 10, 40, 40, .2, 0]], dtype=np.float32))
                self.index += 1
            return rows

    config = AnalysisConfig(imgsz=320, lines=[CountingLine(start=(0, .5), end=(1, .5))])
    summary = process_video(source, tmp_path / "out", config, "", detector=DimVehicle())
    assert summary["tracked"] == 1
    assert summary["counted"] == 1


def test_motion_compensation_keeps_identities_while_the_camera_pans():
    noise = np.random.default_rng(0).integers(0, 255, (24, 60), dtype=np.uint8)
    scene = cv2.cvtColor(cv2.resize(noise, (1200, 480), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)

    def surviving(config):
        engine, frames = Tracker(config, 30), []
        for index in range(24):
            shift = 30 * max(0, index - 8)
            boxes = [[x - shift, y, x - shift + 24, y + 24, .9, 0] for x, y in ((520, 100), (560, 220), (600, 340))]
            tracks = engine.update(np.array(boxes, dtype=np.float32), scene[:, shift:shift + 640].copy())
            frames.append({track.id for track in tracks})
        assert len(frames[0]) == 3
        return frames[0] & frames[-1]

    assert not surviving(AnalysisConfig(tracker="botsort"))
    assert len(surviving(AnalysisConfig(tracker="botsort", motion_compensation=True))) == 3


def test_motion_compensation_requires_botsort():
    with pytest.raises(ValidationError, match="BoT-SORT"):
        AnalysisConfig(tracker="bytetrack", motion_compensation=True)
