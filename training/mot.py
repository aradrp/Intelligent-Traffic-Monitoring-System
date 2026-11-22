"""Evaluate shared detections with both trackers on VisDrone MOT validation clips."""

import argparse
import platform
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

import cv2
import numpy as np
import torch
from trackeval.metrics import CLEAR, HOTA, Identity

from training.common import sha256, write_json
from training.evaluate import METHODS, ious
from vision.analytics import TrafficAnalytics
from vision.config import CLASSES, AnalysisConfig, CountingLine
from vision.detect import Detector
from vision.enhance import Enhancer
from vision.track import Track, Tracker

CATEGORY = {4: 0, 5: 0, 6: 2, 9: 1, 10: 3}
NIGHT = "uav0000117_02622_v"


def annotations(path: Path) -> tuple[dict[int, list[Track]], dict[int, list[tuple]]]:
    ground_truth: dict[int, list[Track]] = defaultdict(list)
    ignores: dict[int, list[tuple]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        frame, identity, x, y, w, h, mark, category = map(int, line.strip().split(",")[:8])
        box = (x, y, x + w, y + h)
        if w <= 0 or h <= 0:
            continue
        if category == 0 or (category in CATEGORY and not mark):
            ignores[frame].append(box)
        if category in CATEGORY and mark and identity >= 0:
            ground_truth[frame].append(Track(identity, box, 1.0, CATEGORY[category]))
    return ground_truth, ignores


def remove_ignored(tracks: list[Track], labels: list[Track], ignored: list[tuple]) -> list[Track]:
    if not ignored:
        return tracks
    zones = np.array(ignored, dtype=float).reshape(-1, 4)
    boxes = np.array([item.box for item in labels], dtype=float).reshape(-1, 4)
    kept = []
    for track in tracks:
        box = np.array(track.box)
        if np.any(ious(box, boxes) >= .5):
            kept.append(track)
            continue
        overlap = np.maximum(0, np.minimum(box[2:], zones[:, 2:]) - np.maximum(box[:2], zones[:, :2])).prod(1)
        if not np.any(overlap > 0.5 * np.prod(box[2:] - box[:2])):
            kept.append(track)
    return kept


def metric_input(truth: list[list[Track]], predictions: list[list[Track]]) -> dict:
    def reindex(frames: list[list[Track]]) -> tuple[list[np.ndarray], int]:
        unique = sorted({track.id for frame in frames for track in frame})
        mapping = {identity: index for index, identity in enumerate(unique)}
        ids = [np.array([mapping[track.id] for track in frame], dtype=int) for frame in frames]
        if any(len(np.unique(frame)) != len(frame) for frame in ids):
            raise ValueError("Duplicate track identity within a frame")
        return ids, len(unique)

    gt_ids, gt_count = reindex(truth)
    pred_ids, pred_count = reindex(predictions)
    similarities = []
    for gt, pred in zip(truth, predictions, strict=True):
        pboxes = np.array([track.box for track in pred], dtype=float).reshape(-1, 4)
        matrix = np.array([ious(np.array(track.box), pboxes) for track in gt]).reshape(len(gt), len(pred))
        similarities.append(matrix)
    return {"gt_ids": gt_ids, "tracker_ids": pred_ids, "num_gt_ids": gt_count,
            "num_tracker_ids": pred_count, "num_gt_dets": sum(map(len, gt_ids)),
            "num_tracker_dets": sum(map(len, pred_ids)), "num_timesteps": len(gt_ids),
            "similarity_scores": similarities}


def metrics_from(values: list[dict]) -> dict:
    hota, clear, identity = values
    return {"hota": float(np.mean(hota["HOTA"])), "mota": float(clear["MOTA"]),
            "idf1": float(identity["IDF1"]), "id_switches": int(clear["IDSW"])}


def run(args: argparse.Namespace) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    detector = Detector(args.weights, args.device)
    options = AnalysisConfig(confidence=.1, imgsz=args.imgsz, hysteresis_px=4, max_gap_seconds=.5,
                             lines=[CountingLine(name="midline", start=(0, .5), end=(1, .5))])
    algorithms = ("bytetrack", "botsort")
    transforms = {method: Enhancer(method) for method in METHODS}
    measures = [HOTA(), CLEAR({"PRINT_CONFIG": False}), Identity({"PRINT_CONFIG": False})]
    overall: dict[tuple[str, str, str, int], dict[str, list[dict]]] = defaultdict(dict)
    rows = []
    totals = []
    file_hashes = {}
    first = next((args.data / "sequences").glob("*/*.jpg"))
    warmup = cv2.imread(str(first))
    for _ in range(10):
        detector.predict([warmup], .1, args.imgsz)
    for annotation in sorted((args.data / "annotations").glob("*.txt")):
        name = annotation.stem
        if args.sequences and name not in args.sequences:
            continue
        candidates = sorted((args.data / "sequences" / name).glob("*.jpg"))
        if args.frames:
            candidates = candidates[:args.frames]
        if not candidates:
            raise ValueError(f"No images for {name}")
        gt, ignored = annotations(annotation)
        if not any(gt.get(int(path.stem)) for path in candidates):
            continue
        file_hashes[name] = sha256(annotation)
        lighting = "night" if name == NIGHT else "daytime"
        for method, transform in transforms.items():
            for stride in args.strides:
                if stride > 1 and method != "raw":
                    continue
                tracks = {key: Tracker(options.model_copy(update={"tracker": key}), args.fps / stride)
                          for key in algorithms}
                predictions: dict[str, list[list[Track]]] = {tracker: [] for tracker in tracks}
                truth = []
                truth_counter = None
                counters: dict[str, TrafficAnalytics] = {}
                elapsed: dict[str, float] = defaultdict(float)
                sample = candidates[::stride]
                for pos, path in enumerate(sample):
                    index = int(path.stem)
                    t0 = perf_counter()
                    frame = cv2.imread(str(path))
                    if frame is None:
                        raise ValueError(f"Unreadable frame {path}")
                    frame_boxes = detector.predict([transform(frame)], .1, args.imgsz)[0]
                    detector.synchronize()
                    elapsed["common"] += perf_counter() - t0
                    if truth_counter is None:
                        size = (frame.shape[1], frame.shape[0])
                        truth_counter = TrafficAnalytics(options, size)
                        counters = {key: TrafficAnalytics(options, size) for key in algorithms}
                        for truth_pos, truth_path in enumerate(candidates):
                            truth_counter.observe(gt.get(int(truth_path.stem), []), truth_pos / args.fps, 0)
                    labels = gt.get(index, [])
                    truth.append(labels)
                    for tracker, engine in tracks.items():
                        t0 = perf_counter()
                        seen = engine.update(frame_boxes, frame)
                        elapsed[tracker] += perf_counter() - t0
                        predictions[tracker].append(remove_ignored(seen, labels, ignored.get(index, [])))
                        counters[tracker].observe(seen, pos * stride / args.fps, 0)
                assert truth_counter is not None
                duration = len(candidates) / args.fps
                reference = truth_counter.result(duration)
                for tracker in tracks:
                    data = metric_input(truth, predictions[tracker])
                    values = [metric.eval_sequence(data) for metric in measures]
                    overall[(lighting, method, tracker, stride)][name] = values
                    speed = len(sample) / (elapsed["common"] + elapsed[tracker])
                    rows.append({"sequence": name, "lighting": lighting, "method": method, "stride": stride,
                                 "tracker": tracker, "frames": len(sample), "gt_ids": data["num_gt_ids"],
                                 "gt_boxes": data["num_gt_dets"], "fps": speed,
                                 "association_fps": len(sample) / elapsed[tracker], **metrics_from(values)})
                    predicted = counters[tracker].result(duration)
                    totals.append({"sequence": name, "lighting": lighting, "method": method, "stride": stride,
                                   "tracker": tracker, "truth": reference["counted"], "pred": predicted["counted"],
                                   "absolute_error": abs(reference["counted"] - predicted["counted"]),
                                   "by_class": {category: {"truth": reference["by_class"].get(category, 0),
                                                           "pred": predicted["by_class"].get(category, 0)}
                                                for category in CLASSES}})
                print(f"{name} {method} stride={stride} ({len(sample)} frames)", flush=True)
    if not rows:
        raise ValueError("No annotated sequences with target vehicles")
    aggregated = []
    for (lighting, method, tracker, stride), items in overall.items():
        combined = [metric.combine_sequences({key: value[i] for key, value in items.items()})
                    for i, metric in enumerate(measures)]
        subset = [r for r in rows if (r["lighting"], r["method"], r["tracker"], r["stride"]) ==
                  (lighting, method, tracker, stride)]
        aggregated.append({"lighting": lighting, "method": method, "tracker": tracker, "stride": stride,
                           "sequences": len(items), "fps_mean": fmean(r["fps"] for r in subset),
                           "hota_sequence_sd": float(np.std([r["hota"] for r in subset], ddof=1))
                           if len(subset) > 1 else None, **metrics_from(combined)})
    settings = options.model_dump(mode="json") | {"clip_frames": args.frames, "nominal_fps": args.fps,
                                                   "strides": args.strides, "classes": CATEGORY,
                                                   "night_sequence": NIGHT, "class_agnostic_mot": True}
    payload = {"kind": "tracking", "name": "VisDrone2019 MOT validation · Vehicle tracks",
               "metadata": detector.metadata() | {"platform": platform.platform(), "annotation_sha256": file_hashes},
               "settings": settings, "weights_sha256": sha256(args.weights),
               "results": rows, "pooled": aggregated}
    write_json(args.output, payload)
    groups = defaultdict(list)
    for row in totals:
        groups[(row["lighting"], row["method"], row["tracker"], row["stride"])].append(row)
    summary = []
    for (lighting, method, tracker, stride), count_rows in groups.items():
        errors = [r["absolute_error"] for r in count_rows]
        class_errors = {category: fmean(abs(r["by_class"][category]["truth"] - r["by_class"][category]["pred"])
                                       for r in count_rows) for category in CLASSES}
        summary.append({"lighting": lighting, "method": method, "tracker": tracker, "stride": stride,
                        "mae": fmean(errors), "rmse": fmean(error**2 for error in errors)**.5,
                        "mae_by_class": class_errors})
    write_json(args.output.with_name("counting.json"), {"kind": "counting",
               "name": "VisDrone · Ground-truth trajectory crossings",
               "settings": settings, "results": totals, "aggregate": summary})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights/yolo11n.pt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--frames", type=int, default=160, help="Initial consecutive frames per clip, 0 for all")
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--strides", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--sequences", nargs="*")
    args = parser.parse_args()
    if args.fps <= 0 or args.frames < 0 or any(stride < 1 for stride in args.strides):
        parser.error("FPS and strides must be positive and frame limit non-negative")
    run(args)


if __name__ == "__main__":
    main()
