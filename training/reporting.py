"""Validate experiment evidence and regenerate figures, tables and qualitative panels."""

import argparse
import csv
import gzip
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import matplotlib
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from training.common import sha256, write_json
from training.evaluate import scores
from vision.config import CLASSES
from vision.enhance import Enhancer

NAMES = {"raw": "Original", "equalize": "Global equalization", "clahe": "CLAHE", "gamma": "Gamma"}
COLORS = ["#426258", "#af7658", "#62997f", "#e1af55"]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def independent_coco(ground_truth: COCO, rows: list[dict], method: str) -> tuple[float, float]:
    detections = []
    for i, item in enumerate(rows, start=1):
        for x1, y1, x2, y2, confidence, category in item["predictions"][method]:
            detections.append({"image_id": i, "category_id": int(category),
                               "bbox": [x1, y1, x2 - x1, y2 - y1], "score": confidence})
    with redirect_stdout(io.StringIO()):
        predicted = ground_truth.loadRes(detections)
        eval_run = COCOeval(ground_truth, predicted, "bbox")
        eval_run.evaluate()
        eval_run.accumulate()
        eval_run.summarize()
    return float(eval_run.stats[0]), float(eval_run.stats[1])


def coco_truth(rows: list[dict], manifest_cases: dict[str, dict]) -> COCO:
    ground_truth = COCO()
    images = []
    boxes: list[dict] = []
    for image_id, row in enumerate(rows, start=1):
        source = manifest_cases[row["file"]]
        width, height = source["size"]
        images.append({"id": image_id, "width": width, "height": height})
        for label in source["annotations"]:
            x1, y1, x2, y2 = label["box"]
            boxes.append({"id": len(boxes) + 1, "image_id": image_id, "category_id": label["category"],
                          "bbox": [x1, y1, x2 - x1, y2 - y1], "iscrowd": int(label["crowd"]),
                          "area": (x2 - x1) * (y2 - y1)})
    ground_truth.dataset = {"info": {}, "images": images, "annotations": boxes,
                            "categories": [{"id": i, "name": name} for i, name in enumerate(CLASSES)]}
    with redirect_stdout(io.StringIO()):
        ground_truth.createIndex()
    return ground_truth


def checked_detection(path: Path, manifest: Path) -> dict:
    result = load(path)
    if result["dataset_sha256"] != sha256(manifest):
        raise ValueError("Result used a different prepared manifest")
    source = load(manifest)
    manifest_cases = {item["file"]: item for item in source["cases"] if item["split"] == "test"}
    expected = {filename: item["lighting"] for filename, item in manifest_cases.items()}
    with gzip.open(path.with_suffix(".predictions.json.gz"), "rt", encoding="utf-8") as stream:
        cases = json.load(stream)
    if len(cases) != len(expected) or {row["file"]: row["lighting"] for row in cases} != expected:
        raise ValueError("Prediction coverage differs from the held-out cases")
    for lighting, methods in result["results"].items():
        selected = [row for row in cases if row["lighting"] == lighting]
        truth = coco_truth(selected, manifest_cases)
        for method, values in methods.items():
            counts = np.array([row["counts"][method] for row in selected]).sum(0)
            operating = scores(counts)
            if len(selected) != values["images"] or not np.allclose(
                operating, [values["precision"], values["recall"], values["f1"]]
            ):
                raise ValueError(f"Counts disagree with metrics for {lighting}/{method}")
            if not 0 <= values["map5095"] <= values["map50"] <= 1:
                raise ValueError(f"Invalid AP values for {lighting}/{method}")
            if not np.allclose(independent_coco(truth, selected, method), [values["map5095"], values["map50"]],
                               atol=1e-6):
                raise ValueError(f"Direct COCOeval AP disagrees for {path.name}: {lighting}/{method}")
            if values["class_support"] != {name: source["counts"]["test"][lighting]["boxes"].get(name, 0)
                                           for name in CLASSES}:
                raise ValueError(f"Class label counts disagree for {lighting}/{method}")
    return result


def checked_tracking(tracking: dict, counting: dict) -> None:
    def row_key(row: dict) -> tuple:
        return tuple(row[key] for key in ("sequence", "lighting", "method", "tracker", "stride"))

    references: dict[tuple, tuple] = {}
    rows = {row_key(row): row for row in tracking["results"]}
    if len(rows) != len(tracking["results"]) or set(rows) != {row_key(row) for row in counting["results"]}:
        raise ValueError("Tracking and counting sequence conditions do not align")
    for key, row in rows.items():
        if not (0 <= row["hota"] <= 1 and 0 <= row["idf1"] <= 1 and row["mota"] <= 1):
            raise ValueError(f"Invalid tracking accuracy for {key}")
        clip = (row["sequence"], row["stride"])
        annotation_support = (row["frames"], row["gt_ids"], row["gt_boxes"])
        if annotation_support != references.setdefault(clip, annotation_support):
            raise ValueError(f"Annotation support changed within a comparison for {key}")
    for row in counting["results"]:
        if row["absolute_error"] != abs(row["truth"] - row["pred"]):
            raise ValueError(f"Inconsistent count error for {row_key(row)}")
        for side in ("truth", "pred"):
            if row[side] != sum(values[side] for values in row["by_class"].values()):
                raise ValueError(f"Per-class counts do not match totals for {row_key(row)}")


def detection_plot(base: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained", sharey=True)
    for ax, light in zip(axes, ("night", "daytime"), strict=True):
        values = [base["results"][light][key]["map5095"] * 100 for key in NAMES]
        coordinates = np.arange(len(values))
        bars = ax.bar(coordinates, values, color=COLORS, width=.66)
        ax.bar_label(bars, labels=[f"{value:.1f}" for value in values], padding=3, fontsize=9)
        ax.set_xticks(coordinates, ["Original", "Global\nHE", "CLAHE", "Gamma"])
        ax.set_title(f"{light.capitalize()} · {base['results'][light]['raw']['images']} images", loc="left")
        ax.set_ylim(0, max(65, max(values) + 15))
        ax.grid(axis="y", color="#e3eae4", linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("COCO mAP@50:95 (%)")
    fig.suptitle("Effect of preprocessing on COCO-pretrained YOLO11n", fontweight="bold")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def paired_plot(base: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained", sharex=True, sharey=True)
    methods = list(NAMES)[1:]
    for ax, light in zip(axes, ("night", "daytime"), strict=True):
        values = base["results"][light]
        ax.axvline(0, color="#879f92", linewidth=1, linestyle="--")
        for index, key in enumerate(methods):
            low, high = (point * 100 for point in values[key]["paired_f1_delta_ci95"])
            delta = (values[key]["f1"] - values["raw"]["f1"]) * 100
            ax.hlines(index, low, high, color=COLORS[index + 1], linewidth=2.5)
            ax.scatter(delta, index, color=COLORS[index + 1], s=30)
        ax.set_yticks(range(len(methods)), [NAMES[key] for key in methods])
        ax.set_title(light.capitalize(), loc="left")
        ax.set_xlabel("Δ micro F1 vs original (percentage points)")
        ax.grid(axis="x", color="#e3eae4")
        ax.spines[["right", "top", "left"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("Paired bootstrap intervals at the fixed operating point", fontweight="bold")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def tracking_plot(tracking: dict, output: Path) -> None:
    subset = [row for row in tracking["pooled"] if row["stride"] == 1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained", sharey=True)
    for ax, light in zip(axes, ["night", "daytime"], strict=True):
        xs = np.arange(len(NAMES))
        for i, (tracker, color) in enumerate((("bytetrack", "#3e775f"), ("botsort", "#c38452"))):
            lookup = {row["method"]: row["hota"] * 100 for row in subset
                      if row["tracker"] == tracker and row["lighting"] == light}
            if lookup:
                ax.bar(xs + (.19 if i else -.19), [lookup[key] for key in NAMES],
                       width=.35, color=color, label="ByteTrack" if i == 0 else "BoT-SORT")
        ax.set_xticks(xs, ["Original", "Global\nHE", "CLAHE", "Gamma"])
        ax.set_title(light.capitalize(), loc="left")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#e3eae4")
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("HOTA (%)")
    axes[-1].legend(frameon=False)
    fig.suptitle("Vehicle tracking on VisDrone MOT validation clips", fontweight="bold")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def quality(manifest: Path, artifact: Path, output: Path) -> None:
    with gzip.open(artifact.with_suffix(".predictions.json.gz"), "rt", encoding="utf-8") as stream:
        predictions = [row for row in json.load(stream) if row["lighting"] == "night"]
    truth = {row["file"]: row for row in load(manifest)["cases"]}
    settings = load(artifact)["settings"]
    examples = []
    for method in NAMES:
        if method == "raw":
            continue
        diffs = [(scores(np.array(case["counts"][method]))[2] -
                  scores(np.array(case["counts"]["raw"]))[2], case["file"], case) for case in predictions
                 if sum(case["counts"]["raw"][::2]) >= 3]
        ordered = sorted(diffs, key=lambda entry: (entry[0], entry[1]))
        for descriptor, (delta, _, case) in (("improvement", ordered[-1]), ("degradation", ordered[0])):
            if (descriptor == "improvement" and delta <= 0) or (descriptor == "degradation" and delta >= 0):
                continue
            frame = cv2.imread(str(manifest.parent / case["file"]))
            panes = []
            for key in ("raw", method):
                image = Enhancer(key, settings["gamma"], settings["clip_limit"])(frame).copy()
                for ann in truth[case["file"]]["annotations"]:
                    x1, y1, x2, y2 = map(int, ann["box"])
                    cv2.rectangle(image, (x1, y1), (x2, y2), (238, 200, 25), 2)
                for x1, y1, x2, y2, confidence, category in case["predictions"][key]:
                    if confidence < settings["confidence"]:
                        continue
                    a, b, c, d = map(int, (x1, y1, x2, y2))
                    cv2.rectangle(image, (a, b), (c, d), (45, 177, 252), 2)
                    cv2.putText(image, f"{CLASSES[int(category)]} {confidence:.2f}", (a, max(14, b - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, .48, (45, 177, 252), 1, cv2.LINE_AA)
                image[:35] = (23, 42, 33)
                cv2.putText(image, NAMES[key] + "  |  GT cyan  /  prediction amber", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, (236, 242, 238), 1, cv2.LINE_AA)
                panes.append(image)
            name = f"{method}-{descriptor}.jpg"
            figure = cv2.resize(np.hstack(panes), (1600, 450), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(output / name), figure)
            examples.append({"method": method, "case": case["file"], "panel": name,
                             "f1_delta": delta, "per_frame_counts": case["counts"]})
    write_json(output / "examples.json", examples)


def markdown(base: dict, fine: dict, tracker: dict, counts: dict) -> str:
    lines = ["# Measured result tables", "", "All values are generated from recorded JSON evidence.", "",
             "## Detection", "",
             "| Model | Light | Method | mAP50 | mAP50:95 | Precision | Recall | F1 | ΔF1 95% CI (pp) | "
             "Enhance ms | Inference ms | Images/s |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in (base, fine):
        for light, results in run["results"].items():
            for method, row in results.items():
                acc = " | ".join(f"{row[key]:.4f}" for key in ("map50", "map5095", "precision", "recall", "f1"))
                ci = " to ".join(f"{value * 100:+.2f}" for value in row["paired_f1_delta_ci95"])
                lines.append(f"| {run['name']} | {light} | {NAMES[method]} | {acc} | {ci} | "
                             f"{row['enhance_ms']:.3f} | {row['infer_ms']:.2f} | {row['image_pipeline_fps']:.1f} |")
    lines.extend(["", "### COCO AP by class", "", "| Model | Lighting | Method | Car | Bus | Truck | Motorcycle |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
    for run in (base, fine):
        for light, results in run["results"].items():
            for method, row in results.items():
                values = " | ".join(f"{value:.4f}" if value is not None else "—"
                                    for value in row["ap_by_class"].values())
                lines.append(f"| {run['name']} | {light} | {NAMES[method]} | {values} |")
    lines.extend(["", "## Tracking and counting", "",
                  "| Lighting | Method | Tracker | Stride | Sequences | HOTA | IDF1 | MOTA | ID switches | "
                  "Pipeline FPS | Count MAE | Count RMSE |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in tracker["pooled"]:
        key = ("lighting", "method", "tracker", "stride")
        metrics = next(record for record in counts["aggregate"] if all(row[k] == record[k] for k in key))
        lines.append(f"| {row['lighting']} | {NAMES[row['method']]} | {row['tracker']} | {row['stride']} | "
                     f"{row['sequences']} | {row['hota']:.4f} | {row['idf1']:.4f} | {row['mota']:.4f} | "
                     f"{row['id_switches']} | {row['fps_mean']:.1f} | {metrics['mae']:.2f} | {metrics['rmse']:.2f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/bdd-pilot/manifest.json"))
    parser.add_argument("--runs", type=Path, default=Path("runtime/research"))
    parser.add_argument("--training", type=Path, default=Path("runtime/training/latest.json"))
    parser.add_argument("--publish", type=Path, default=Path("research"))
    args = parser.parse_args()
    base = checked_detection(args.runs / "detection-pretrained.json", args.manifest)
    fine = checked_detection(args.runs / "detection-finetuned.json", args.manifest)
    training = load(args.training)
    if training["best_sha256"] != fine["weights_sha256"] or training["weights_sha256"] != base["weights_sha256"]:
        raise ValueError("Evaluation checkpoints differ from training provenance")
    if training["dataset_sha256"] != base["dataset_sha256"]:
        raise ValueError("Training and evaluation used different dataset manifests")
    if {k: v for k, v in base["settings"].items() if k not in {"name", "methods"}} != {
        k: v for k, v in fine["settings"].items() if k not in {"name", "methods"}
    }:
        raise ValueError("Fine-tuned run changed evaluation settings")
    tracking, counting = (load(args.runs / name) for name in ("tracking.json", "counting.json"))
    if tracking["weights_sha256"] != base["weights_sha256"] or not tracking["results"]:
        raise ValueError("Tracking used unexpected weights or has no sequence results")
    checked_tracking(tracking, counting)
    with Path(training["results_csv"]).open(encoding="utf-8", newline="") as stream:
        epochs = [{key.strip(): float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if not epochs:
        raise ValueError("Training recorded no actual epochs")
    training_evidence = {
        "name": "YOLO11n · Fine-tuning with MLflow", "kind": "training",
        "metadata": {key: training[key] for key in ("device", "hardware", "platform", "torch", "ultralytics")},
        "weights_sha256": training["best_sha256"], "dataset_sha256": training["dataset_sha256"],
        "settings": training["settings"], "results": {"epochs": epochs, "seconds": training["seconds"],
                                                      "mlflow_run": training["mlflow_run"],
                                                      "initial_weights_sha256": training["weights_sha256"]},
    }
    for name, data in (("detection-pretrained", base), ("detection-finetuned", fine), ("tracking", tracking),
                       ("counting", counting), ("training", training_evidence)):
        write_json(args.publish / "results" / f"{name}.json", data)
    figures = args.publish / "figures"
    figures.mkdir(exist_ok=True, parents=True)
    detection_plot(base, figures / "preprocessing.png")
    paired_plot(base, figures / "paired-f1.png")
    tracking_plot(tracking, figures / "tracking.png")
    (args.publish / "TABLES.md").write_text(markdown(base, fine, tracking, counting), encoding="utf-8")
    local_diagnostics = args.runs / "qualitative"
    local_diagnostics.mkdir(exist_ok=True)
    quality(args.manifest, args.runs / "detection-pretrained.json", local_diagnostics)
    print(f"Verified and generated evidence in {args.publish}", flush=True)


if __name__ == "__main__":
    main()
