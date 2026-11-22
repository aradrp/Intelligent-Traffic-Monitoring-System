"""Submit an actual vehicle video and verify application outputs and HTTP range playback."""

import argparse
import json
import time
from pathlib import Path

import av
import httpx

from backend.storage import MODELS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--url", default="http://localhost:5173")
    parser.add_argument("--output", type=Path, default=Path("runtime/smoke"))
    parser.add_argument("--require-crossing", action="store_true")
    parser.add_argument("--wait", type=float, default=240)
    parser.add_argument("--tracker", choices=["bytetrack", "botsort"], default="bytetrack")
    parser.add_argument("--model", choices=MODELS, default="yolo11n")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with httpx.Client(base_url=args.url + "/api/v1", timeout=30) as client:
        client.get("/health").raise_for_status()
        with args.video.open("rb") as file:
            uploaded = client.post("/videos/upload", files={"file": (args.video.name, file, "video/mp4")})
        video = uploaded.raise_for_status().json()
        job = client.post("/jobs", json={
            "video_id": video["id"], "config": {"tracker": args.tracker, "model": args.model,
                                               "batch": 4, "interval_seconds": 2,
                                               "lines": [{"name": "main", "start": [0, .5], "end": [1, .5]}]},
        }).raise_for_status().json()
        key = job["id"]
        deadline = time.monotonic() + args.wait
        while job["state"] in {"queued", "running"} and time.monotonic() < deadline:
            time.sleep(.6)
            job = client.get(f"/jobs/{key}").raise_for_status().json()
        if job["state"] != "completed":
            raise RuntimeError(f"Job did not complete: {job}")
        summary = client.get(f"/jobs/{key}/results").raise_for_status().json()
        trend = client.get("/analytics/timeseries", params={"job_id": key}).raise_for_status().json()
        vehicles = client.get("/analytics/vehicles", params={"job_id": key, "limit": 1000}).raise_for_status().json()
        events = client.get("/analytics/crossings", params={"job_id": key, "limit": 1000}).raise_for_status().json()
        assert summary["timeseries"] == trend and summary["tracked"] == len(vehicles)
        assert summary["counted"] == len(events)
        if args.require_crossing:
            assert summary["tracked"] > 0 and events
        video_url = f"/jobs/{key}/artifacts/annotated.mp4"
        ranged = client.get(video_url, headers={"Range": "bytes=0-511"}).raise_for_status()
        assert ranged.status_code == 206 and len(ranged.content) == 512
        output = args.output / f"{args.tracker}-annotated.mp4"
        with client.stream("GET", video_url, params={"download": "true"}) as response:
            response.raise_for_status()
            assert "attachment" in response.headers["content-disposition"]
            with output.open("wb") as stream:
                for chunk in response.iter_bytes():
                    stream.write(chunk)
        with av.open(str(output)) as container:
            assert container.streams.video[0].codec_context.name == "h264"
            frames = sum(1 for _ in container.decode(video=0))
        assert frames == summary["processed_frames"]
        data = {"job_id": key, "tracker": args.tracker, "model": args.model, "frames": frames,
                "tracked": len(vehicles),
                "crossings": len(events), "processing_fps": summary["processing_fps"], "range_status": 206}
        (args.output / f"{args.tracker}-smoke.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
