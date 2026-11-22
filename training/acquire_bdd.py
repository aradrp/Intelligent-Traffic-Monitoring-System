"""Fetch the pinned BDD100K research mirror and selected validation images."""

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://huggingface.co/datasets/dgural/bdd100k/resolve"
REVISION = "c2e7f266756bcd07b87f1a45a35937c8eac20241"
SAMPLES_HASH = "1e8853904e2926c434557bb90a36b1638ac03ebb77adfc21f04d821a6a998a09"
DEST = Path("datasets/downloads")


def acquire(url: str, path: Path, expected: int | None = None) -> None:
    if path.is_file() and (expected is None or path.stat().st_size == expected):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "TrafficResearch/1.0"})
            with urllib.request.urlopen(request, timeout=35) as response:
                content = response.read()
            if expected is not None and len(content) != expected:
                raise ValueError(f"Unexpected response size from {url}")
            temp = path.with_suffix(".download")
            temp.write_bytes(content)
            temp.replace(path)
            return
        except (OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def mirror_records() -> list[dict]:
    path = DEST / "bdd-samples.json"
    acquire(f"{BASE}/{REVISION}/samples.json", path, 71044139)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SAMPLES_HASH:
        raise ValueError("BDD mirror sample metadata hash differs from pinned revision")
    frames = []
    for entry in json.loads(data)["samples"]:
        lighting = entry.get("timeofday")
        if not lighting:
            continue
        info = entry["metadata"]
        w, h = info["width"], info["height"]
        attributes = {"timeofday": lighting["label"]}
        for key in ("scene", "weather"):
            if entry.get(key):
                attributes[key] = entry[key]["label"]
        objects = []
        for item in (entry.get("detections") or {}).get("detections", []):
            x, y, width, height = item["bounding_box"]
            objects.append({
                "category": item["label"],
                "box2d": dict(x1=x*w, y1=y*h, x2=(x+width)*w, y2=(y+height)*h),
                "attributes": {key: item[key] for key in ("occluded", "truncated", "crowd") if key in item},
            })
        frames.append({"name": Path(entry["filepath"]).name, "attributes": attributes, "labels": objects,
                       "remote_size": info["size_bytes"]})
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/configs/bdd-pilot.json"))
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    import random

    config = json.loads(args.config.read_text(encoding="utf-8"))
    rng = random.Random(config["seed"])
    frames = mirror_records()
    source = config["sources"]["bdd100k-official-val"]
    Path(source["labels"]).write_text(json.dumps(frames), encoding="utf-8")
    # Import only the selection helper after writing annotation data.
    from training.selection import choose, group_for

    selected = []
    used: set[str] = set()
    for spec in config["splits"].values():
        subset = choose(frames, spec["per_lighting"], rng, used, config["group_by_filename_prefix"])
        selected.extend(subset)
        used.update(group_for(frame, config["group_by_filename_prefix"]) for frame in subset)

    def download(frame: dict) -> None:
        name = frame["name"]
        acquire(f"{BASE}/{REVISION}/data/{name}", Path(source["images"]) / name, frame["remote_size"])

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for idx, _ in enumerate(pool.map(download, selected), start=1):
            if idx % 100 == 0:
                print(f"{idx}/{len(selected)} BDD100K images", flush=True)
    print(f"Downloaded {len(selected)} BDD100K images", flush=True)


if __name__ == "__main__":
    main()
