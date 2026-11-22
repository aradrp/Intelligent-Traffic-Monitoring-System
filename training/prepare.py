"""Create frozen, group-disjoint YOLO splits and a geometry-preserving evaluation manifest."""

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2

from training.common import sha256, write_json
from training.selection import choose, group_for
from vision.config import CLASSES

MAPPING = {name: i for i, name in enumerate(CLASSES)} | {"motor": CLASSES.index("motorcycle")}


def bdd_frames(annotation: Path) -> list[dict]:
    content = json.loads(annotation.read_text(encoding="utf-8"))
    return content["frames"] if isinstance(content, dict) else content


def box2d(label: dict, width: int, height: int) -> list[float] | None:
    source = label.get("box2d")
    if source is None:
        return None
    x1, y1, x2, y2 = (float(source[k]) for k in ("x1", "y1", "x2", "y2"))
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
    return [x1, y1, x2, y2] if x2 > x1 and y2 > y1 else None


def prepare(config: dict, output: Path) -> None:
    output = output.resolve()
    rng = random.Random(config["seed"])
    sources = config["sources"]
    if set(config["splits"]) != {"train", "val", "test"}:
        raise ValueError("The configuration must define train, val and test splits")
    frames = {name: bdd_frames(Path(info["labels"])) for name, info in sources.items()}
    groups: set[str] = set()
    use_prefix = config.get("group_by_filename_prefix", False)
    image_hashes = set()
    manifest = []
    selections = {}
    for split, specification in config["splits"].items():
        source = specification["source"]
        chosen = choose(frames[source], specification["per_lighting"], rng, groups, use_prefix)
        selections[split] = (source, chosen)
        groups.update(group_for(frame, use_prefix) for frame in chosen)
        image_names = {Path(frame["name"]).name for frame in chosen}
        label_names = {Path(name).stem + ".txt" for name in image_names}
        for folder, expected in (("images", image_names), ("labels", label_names)):
            unexpected = {path.name for path in (output / folder / split).glob("*")} - expected
            if unexpected:
                raise ValueError(f"{folder}/{split} contains stale files. Use a fresh output directory.")
    for split, (source, chosen) in selections.items():
        source_root = Path(sources[source]["images"])
        for frame in chosen:
            filename = Path(frame["name"]).name
            group = group_for(frame, use_prefix)
            image_file = source_root / filename
            image = cv2.imread(str(image_file))
            if image is None:
                raise ValueError(f"Cannot decode {image_file}")
            digest = sha256(image_file)
            if digest in image_hashes:
                raise ValueError(f"Repeated image content: {image_file}")
            image_hashes.add(digest)
            h, w = image.shape[:2]
            annotations: list[dict] = []
            for label in frame.get("labels") or []:
                category = MAPPING.get(label["category"])
                if category is None:
                    continue
                box = box2d(label, w, h)
                if box is None:
                    continue
                attributes = label.get("attributes") or {}
                crowd = bool(label.get("iscrowd") or attributes.get("crowd") or attributes.get("iscrowd"))
                annotations.append({"box": box, "category": category, "crowd": crowd})
            relative = f"images/{split}/{filename}"
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(image_file, target)
            label_file = output / "labels" / split / (Path(filename).stem + ".txt")
            label_file.parent.mkdir(parents=True, exist_ok=True)
            yolo = []
            for label in annotations:
                if label["crowd"]:
                    continue
                x1, y1, x2, y2 = label["box"]
                normalized = ((x1 + x2) / (2*w), (y1 + y2) / (2*h), (x2 - x1) / w, (y2 - y1) / h)
                yolo.append(f"{label['category']} " + " ".join(f"{v:.8f}" for v in normalized))
            label_file.write_text("\n".join(yolo) + ("\n" if yolo else ""), encoding="utf-8")
            manifest.append({"file": relative, "group": group, "split": split,
                             "lighting": frame["attributes"]["timeofday"], "source_split": source,
                             "size": [w, h], "sha256": digest, "annotations": annotations})
        (output / "labels" / f"{split}.cache").unlink(missing_ok=True)
    counts: dict[str, dict] = {}
    for split in config["splits"]:
        counts[split] = {}
        for lighting in ("daytime", "night"):
            entries = [item for item in manifest if item["split"] == split and item["lighting"] == lighting]
            counts[split][lighting] = {"images": len(entries), "boxes": dict(Counter(
                CLASSES[label["category"]] for item in entries for label in item["annotations"] if not label["crowd"]
            )), "crowd_boxes": sum(label["crowd"] for item in entries for label in item["annotations"])}
    write_json(output / "manifest.json", {"settings": config, "cases": manifest, "counts": counts})
    descriptor = {"path": output.as_posix(), "train": "images/train", "val": "images/val",
                  "test": "images/test", "names": list(CLASSES)}
    write_json(output / "data.yaml", descriptor)
    visual = output / "annotation_examples"
    visual.mkdir(exist_ok=True)
    for light in ("daytime", "night"):
        for item in [x for x in manifest if x["split"] == "val" and x["lighting"] == light][:3]:
            overlay = cv2.imread(str(output / item["file"]))
            for label in item["annotations"]:
                x1, y1, x2, y2 = map(int, label["box"])
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 200, 250), 2)
                cv2.putText(overlay, CLASSES[label["category"]], (x1, max(12, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 200, 250), 1)
            cv2.imwrite(str(visual / Path(item["file"]).name), overlay)
    print(json.dumps(counts, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(json.loads(args.config.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()
