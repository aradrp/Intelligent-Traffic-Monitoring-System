from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend import main
from backend.config import settings
from backend.db import Base, Job, engine
from backend.worker import reclaim, retain, run_one
from scripts.make_demo import make


@pytest.fixture
def app(monkeypatch, tmp_path: Path):
    engine.cache_clear()
    cfg = settings()
    monkeypatch.setattr(cfg, "database_url", "sqlite:///" + (tmp_path / "test.sqlite").as_posix())
    monkeypatch.setattr(cfg, "storage", tmp_path / "storage")
    monkeypatch.setattr(cfg, "weights_dir", tmp_path / "weights")
    cfg.weights_dir.mkdir()
    (cfg.weights_dir / "yolo11n.pt").write_bytes(b"test-weight-file")
    Base.metadata.create_all(engine())
    with TestClient(main.app) as client:
        yield client
    engine().dispose()
    engine.cache_clear()


def upload(app, tmp_path):
    video = tmp_path / "input.mp4"
    make(video, frames=4)
    with video.open("rb") as stream:
        response = app.post("/api/v1/videos/upload", files={"file": ("../input.mp4", stream, "video/mp4")})
    assert response.status_code == 201, response.text
    assert response.json()["name"] == "input.mp4"
    return response.json()["id"]


def test_upload_job_restart_worker_artifacts_analytics_deletion(app, tmp_path, monkeypatch):
    import numpy as np

    from vision.video import process_video

    class EmptyDetector:
        def predict(self, frames, *_):
            return [np.empty((0, 6), dtype=np.float32) for _ in frames]

    def process(*args, **kwargs):
        return process_video(*args, detector=EmptyDetector(), **kwargs)

    monkeypatch.setattr("backend.worker.process_video", process)
    assert app.get("/api/v1/health").json()["status"] == "ok"
    asset = upload(app, tmp_path)
    job = app.post("/api/v1/jobs", json={"video_id": asset})
    assert job.status_code == 201, job.text
    key = job.json()["id"]
    assert app.delete(f"/api/v1/videos/{asset}").status_code == 409
    assert app.get(f"/api/v1/jobs/{key}/results").status_code == 409
    with Session(engine()) as db:
        interrupted = db.get_one(Job, key)
        interrupted.state = "running"
        interrupted.attempts = 1
        db.commit()
    reclaim()
    assert app.get(f"/api/v1/jobs/{key}").json()["state"] == "queued"
    assert run_one()
    state = app.get(f"/api/v1/jobs/{key}").json()
    assert state["state"] == "completed"
    assert state["attempts"] == 2
    output = app.get(f"/api/v1/jobs/{key}/results").json()
    assert output["processed_frames"] == 4
    assert app.get("/api/v1/analytics/summary").json()["processed_videos"] == 1
    assert app.get(f"/api/v1/analytics/timeseries?job_id={key}").json() == output["timeseries"]
    result = app.get(f"/api/v1/jobs/{key}/artifacts/annotated.mp4", headers={"Range": "bytes=0-63"})
    assert result.status_code == 206 and len(result.content) == 64
    csv = app.get(f"/api/v1/jobs/{key}/artifacts/crossings.csv?download=true")
    assert csv.status_code == 200 and "attachment" in csv.headers["content-disposition"]
    assert app.get(f"/api/v1/jobs/{key}/artifacts/.env").status_code == 404
    assert app.delete(f"/api/v1/videos/{asset}").status_code == 204
    assert app.get(f"/api/v1/jobs/{key}").status_code == 404
    retain()
    assert not list((settings().storage / "uploads").glob("*.mp4"))
    assert not list((settings().storage / "jobs").glob("*"))


def test_reject_unreadable_unsupported_and_missing(app):
    assert app.post("/api/v1/videos/upload", files={"file": ("x.exe", b"bad")}).status_code == 415
    assert app.post("/api/v1/videos/upload", files={"file": ("x.mp4", b"bad")}).status_code == 422
    assert app.post("/api/v1/jobs", json={"video_id": "invalid"}).status_code == 422
    assert app.get("/api/v1/jobs/890806ce-abfa-4060-a94a-a9e432e6b821").status_code == 404


def test_upload_size_enforced_before_and_after_parsing(app, monkeypatch):
    monkeypatch.setattr(settings(), "max_upload_mb", 1)
    for size in (1024**2 + 1, 1024**2 + 100_000):
        response = app.post("/api/v1/videos/upload", files={"file": ("large.mp4", b"0" * size)})
        assert response.status_code == 413


def test_worker_fails_without_exposing_exception(app, tmp_path, monkeypatch):
    def fail(*_, **__):
        raise ValueError("internal-path-z")

    monkeypatch.setattr("backend.worker.process_video", fail)
    key = app.post("/api/v1/jobs", json={"video_id": upload(app, tmp_path)}).json()["id"]
    assert run_one()
    job = app.get(f"/api/v1/jobs/{key}").json()
    assert job["state"] == "failed"
    assert "internal-path-z" not in job["error"]
