"""Paired, interleaved detection evaluation with fixed checkpoints and COCO AP."""

import argparse
import gc
import gzip
import json
import platform
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import psutil
import torch
import ultralytics
from torchmetrics.detection import MeanAveragePrecision

from training.common import sha256, write_json
from vision.config import CLASSES
from vision.detect import Detector
from vision.enhance import Enhancer

METHODS = ("raw", "equalize", "clahe", "gamma")
BACKGROUND = len(CLASSES)


def ious(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    intersection = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]))
    intersection = np.prod(intersection, axis=1)
    union = np.prod(box[2:] - box[:2]) + np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def confusion(rows: np.ndarray, labels: list[dict], cutoff: float, *, class_aware: bool = False) -> np.ndarray:
    matrix = np.zeros((BACKGROUND + 1, BACKGROUND + 1), dtype=np.int64)
    regular = [label for label in labels if not label["crowd"]]
    boxes = np.array([label["box"] for label in regular]).reshape(-1, 4)
    categories = np.array([label["category"] for label in regular])
    crowd = {category: np.array([label["box"] for label in labels
                                 if label["crowd"] and label["category"] == category])
             .reshape(-1, 4) for category in range(BACKGROUND)}
    available = np.ones(len(regular), dtype=bool)
    for row in sorted(rows[rows[:, 4] >= cutoff], key=lambda row: -row[4]):
        category = int(row[5])
        scores = ious(row[:4], boxes)
        valid = np.flatnonzero((scores >= .5) & available)
        same = valid[categories[valid] == category]
        match = same if len(same) or class_aware else valid
        if len(match):
            selected = match[np.argmax(scores[match])]
            available[selected] = False
            matrix[int(categories[selected]), category] += 1
        else:
            areas = np.maximum(0, np.minimum(row[2:4], crowd[category][:, 2:]) -
                               np.maximum(row[:2], crowd[category][:, :2])).prod(1)
            if not np.any(areas >= .5 * np.prod(row[2:4] - row[:2])):
                matrix[BACKGROUND, category] += 1
    for category in categories[available]:
        matrix[int(category), BACKGROUND] += 1
    return matrix


def totals(matrix: np.ndarray) -> np.ndarray:
    tp = int(np.trace(matrix[:BACKGROUND, :BACKGROUND]))
    return np.array([tp, int(matrix[:, :BACKGROUND].sum()) - tp, int(matrix[:BACKGROUND].sum()) - tp])


def scores(counts: np.ndarray) -> tuple[float, float, float]:
    tp, fp, fn = counts
    return float(tp / max(1, tp + fp)), float(tp / max(1, tp + fn)), float(2 * tp / max(1, 2 * tp + fp + fn))


def target_for(labels: list[dict]) -> dict:
    return {
        "boxes": torch.tensor([label["box"] for label in labels], dtype=torch.float32).reshape(-1, 4),
        "labels": torch.tensor([label["category"] for label in labels], dtype=torch.int64),
        "iscrowd": torch.tensor([label["crowd"] for label in labels], dtype=torch.int64),
    }


def ap_for(rows: list[np.ndarray], targets: list[dict]) -> dict:
    metric = MeanAveragePrecision(box_format="xyxy", class_metrics=True, backend="pycocotools")
    metric.update([{"boxes": torch.tensor(arr[:, :4], dtype=torch.float32),
                    "scores": torch.tensor(arr[:, 4], dtype=torch.float32),
                    "labels": torch.tensor(arr[:, 5], dtype=torch.int64)} for arr in rows], targets)
    value = metric.compute()
    support = Counter(int(category) for target in targets
                      for category in target["labels"][target["iscrowd"] == 0])
    per_class: dict[str, float | None] = dict.fromkeys(CLASSES)
    for category, ap in zip(value["classes"].reshape(-1), value["map_per_class"].reshape(-1), strict=True):
        if float(ap) >= 0:
            per_class[CLASSES[int(category)]] = float(ap)
    return {"map50": float(value["map_50"]), "map5095": float(value["map"]), "ap_by_class": per_class,
            "class_support": {name: support[i] for i, name in enumerate(CLASSES)}}


def interval(matrix: np.ndarray, baseline: np.ndarray, repeats: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    improvement = []
    for _ in range(repeats):
        indices = rng.integers(len(matrix), size=len(matrix))
        improvement.append(scores(matrix[indices].sum(0))[2] - scores(baseline[indices].sum(0))[2])
    return np.percentile(improvement, [2.5, 97.5]).tolist()


def enhancement_memory(image: np.ndarray, transforms: dict) -> dict:
    # RSS sampled while each returned image is live after a warmup. The allocator may reuse pages.
    process = psutil.Process()
    result: dict[str, dict] = {}
    for method, transform in transforms.items():
        warmup = transform(image)
        del warmup
        gc.collect()
        before = process.memory_info().rss
        peaks = [before]
        for _ in range(20):
            transformed = transform(image)
            peaks.append(process.memory_info().rss)
            del transformed
        result[method] = {"output_buffer_bytes": 0 if method == "raw" else image.nbytes,
                          "retained_rss_delta_bytes": max(peaks) - before}
    return result


def evaluate(args: argparse.Namespace) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    source = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = [item for item in source["cases"] if item["split"] == "test"]
    if not cases or len({case["group"] for case in cases}) != len(cases):
        raise ValueError("Evaluation requires a nonempty test split with independent groups")
    info = args.manifest.parent
    rng = random.Random(args.seed)
    rng.shuffle(cases)
    transforms = {method: Enhancer(method, args.gamma, args.clip_limit) for method in args.methods}
    detector = Detector(args.weights, args.device)
    first = cv2.imread(str(info / cases[0]["file"]))
    for _ in range(6):
        for transform in transforms.values():
            detector.predict([transform(first)], args.ap_floor, args.imgsz)
    detector.synchronize()
    memory = enhancement_memory(first, transforms)
    predictions: dict[str, list[np.ndarray]] = {method: [] for method in transforms}
    times: dict[str, list[tuple[float, float, float]]] = {method: [] for method in transforms}
    matrices: dict[str, list[np.ndarray]] = {method: [] for method in transforms}
    operating_counts: dict[str, list[np.ndarray]] = {method: [] for method in transforms}
    for index, case in enumerate(cases):
        path = info / case["file"]
        if sha256(path) != case["sha256"]:
            raise ValueError(f"Image checksum mismatch: {path}")
        start = perf_counter()
        frame = cv2.imread(str(path))
        decode_ms = (perf_counter() - start) * 1000
        if frame is None or list(frame.shape[:2][::-1]) != case["size"]:
            raise ValueError(f"Image geometry mismatch: {path}")
        methods = list(transforms)
        rng.shuffle(methods)
        for method in methods:
            start = perf_counter()
            transformed = transforms[method](frame)
            enhance_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            rows = detector.predict([transformed], args.ap_floor, args.imgsz)[0]
            detector.synchronize()
            infer_ms = (perf_counter() - start) * 1000
            predictions[method].append(rows)
            times[method].append((enhance_ms, infer_ms, decode_ms))
            matrices[method].append(confusion(rows, case["annotations"], args.confidence))
            operating_counts[method].append(totals(confusion(rows, case["annotations"], args.confidence,
                                                             class_aware=True)))
        if (index + 1) % 100 == 0:
            print(f"{index + 1}/{len(cases)} held-out clips", flush=True)
    targets = [target_for(case["annotations"]) for case in cases]
    result: dict[str, dict] = {}
    for lighting in ("night", "daytime"):
        indices = [i for i, case in enumerate(cases) if case["lighting"] == lighting]
        if not indices:
            continue
        result[lighting] = {}
        for method in transforms:
            group_predictions = [predictions[method][i] for i in indices]
            selected = np.array([matrices[method][i] for i in indices])
            count_matrix = selected.sum(0)
            counts = np.array([operating_counts[method][i] for i in indices])
            precision, recall, f1 = scores(counts.sum(0))
            timing = np.array([times[method][i] for i in indices])
            summary = ap_for(group_predictions, [targets[i] for i in indices])
            summary.update(precision=precision, recall=recall, f1=f1,
                           enhance_ms=float(np.mean(timing[:, 0])), infer_ms=float(np.mean(timing[:, 1])),
                           infer_p95_ms=float(np.percentile(timing[:, 1], 95)),
                           image_pipeline_fps=float(1000 / timing.sum(1).mean()),
                           image_pipeline_p95_ms=float(np.percentile(timing.sum(1), 95)),
                           confusion=count_matrix.tolist(), images=len(indices))
            if "raw" in matrices:
                base = np.array([operating_counts["raw"][i] for i in indices])
                summary["paired_f1_delta_ci95"] = interval(counts, base, args.bootstrap, args.seed)
            result[lighting][method] = summary
    payload = {
        "kind": "detection", "name": args.name, "dataset_sha256": sha256(args.manifest),
        "dataset_counts": source["counts"], "weights_sha256": sha256(args.weights),
        "metadata": detector.metadata() | {"ultralytics": ultralytics.__version__, "opencv": cv2.__version__,
                                           "platform": platform.platform()},
        "settings": {k: v for k, v in vars(args).items() if not isinstance(v, Path)}
        | {"batch": 1, "nms_iou": .7, "max_det": 300, "coco_max_det": 100},
        "labels": list(CLASSES) + ["background"], "memory": memory, "results": result,
    }
    write_json(args.output, payload)
    with gzip.open(args.output.with_suffix(".predictions.json.gz"), "wt", encoding="utf-8") as stream:
        json.dump([{"file": case["file"], "lighting": case["lighting"],
                    "predictions": {method: predictions[method][i].tolist() for method in transforms},
                    "timing_ms": {method: times[method][i] for method in transforms},
                    "counts": {method: operating_counts[method][i].tolist() for method in transforms}}
                   for i, case in enumerate(cases)], stream)
    print(args.output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights/yolo11n.pt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="COCO-pretrained YOLO11n")
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--ap-floor", type=float, default=.001)
    parser.add_argument("--gamma", type=float, default=.6)
    parser.add_argument("--clip-limit", type=float, default=2)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.ap_floor <= args.confidence <= 1 or args.bootstrap < 1:
        parser.error("Expected 0 < AP floor <= confidence <= 1 and at least one bootstrap replicate")
    evaluate(args)


if __name__ == "__main__":
    main()
