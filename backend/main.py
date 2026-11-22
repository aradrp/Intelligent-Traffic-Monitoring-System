import logging
from collections import Counter
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

import av
from fastapi import Depends, FastAPI, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from backend.config import settings
from backend.db import (
    CountingEvent,
    Experiment,
    Job,
    ModelVersion,
    Summary,
    VehicleTrack,
    Video,
    session,
    utcnow,
)
from backend.middleware import LimitUploadBody
from backend.schemas import JobOut, ModelOut, NewJob, VideoOut
from backend.storage import ARTIFACTS, INPUTS, MODELS, display_name, probe, result_path, source_path
from training.common import sha256

log = logging.getLogger(__name__)
app = FastAPI(title="TrafficScope API", version="1.0")
cfg = settings()
app.add_middleware(LimitUploadBody)
app.add_middleware(CORSMiddleware, allow_origins=[value.strip() for value in cfg.cors.split(",") if value.strip()],
                   allow_methods=["GET", "POST", "DELETE", "HEAD"], allow_headers=["Content-Type", "Range"])
DB = Annotated[Session, Depends(session)]
PREFIX = "/api/v1"


def video_for(db: Session, key: str, lock: bool = False) -> Video:
    query = select(Video).where(Video.id == key, Video.deleted_at.is_(None))
    found = db.scalar(query.with_for_update() if lock else query)
    if found is None:
        raise HTTPException(404, "Video was not found")
    return found


def job_for(db: Session, key: UUID) -> Job:
    found = db.scalar(select(Job).join(Video).where(Job.id == str(key), Video.deleted_at.is_(None)))
    if found is None:
        raise HTTPException(404, "Job was not found")
    return found


def summary_for(db: Session, key: UUID) -> dict:
    job = job_for(db, key)
    item = db.get(Summary, job.id)
    if job.state != "completed" or item is None:
        raise HTTPException(409, "Results are unavailable while this job is pending or failed")
    return item.data


@app.get(f"{PREFIX}/health")
def health(db: DB) -> dict:
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        log.exception("database health check failed")
        raise HTTPException(503, "Database is unavailable") from None
    return {"status": "ok"}


@app.post(f"{PREFIX}/videos/upload", response_model=VideoOut, status_code=201)
def upload(file: UploadFile, db: DB) -> Video:
    name = display_name(file.filename or "")
    extension = Path(name).suffix.lower()
    if extension not in INPUTS:
        raise HTTPException(415, "Supported formats are MP4, MOV, M4V, AVI, MKV and WebM")
    amount = 0
    limit = cfg.max_upload_mb * 1024 * 1024
    if file.size is not None and file.size > limit:
        raise HTTPException(413, "Video exceeds the upload limit")
    key = str(uuid4())
    disk = source_path(cfg, key, extension)
    disk.parent.mkdir(parents=True, exist_ok=True)
    temp = disk.with_suffix(".upload")
    try:
        with temp.open("xb") as stream:
            while chunk := file.file.read(1024 * 1024):
                amount += len(chunk)
                if amount > limit:
                    raise HTTPException(413, "Video exceeds the upload limit")
                stream.write(chunk)
        try:
            width, height, duration = probe(temp, extension, cfg)
        except (ValueError, av.FFmpegError, IndexError, EOFError):
            raise HTTPException(422, "Unreadable video or video exceeds media limits") from None
        video = Video(id=key, name=name, extension=extension, size_bytes=amount,
                      duration_s=duration, width=width, height=height)
        disk = temp.replace(disk)
        db.add(video)
        db.commit()
    except Exception:
        disk.unlink(missing_ok=True)
        raise
    finally:
        temp.unlink(missing_ok=True)
    db.refresh(video)
    return video


@app.delete(f"{PREFIX}/videos/{{key}}", status_code=204)
def remove_video(key: UUID, db: DB) -> None:
    video = video_for(db, str(key), lock=True)
    active = db.scalar(select(Job.id).where(Job.video_id == video.id, Job.state.in_(["queued", "running"])))
    if active:
        raise HTTPException(409, "Video has a queued or running job")
    video.deleted_at = utcnow()
    db.commit()


@app.get(f"{PREFIX}/models", response_model=list[ModelOut])
def models() -> list[ModelOut]:
    return [ModelOut(key=key, name=title, available=(cfg.weights_dir / filename).is_file())
            for key, (title, filename) in MODELS.items()]


@app.post(f"{PREFIX}/jobs", response_model=JobOut, status_code=201)
def submit(request: NewJob, db: DB) -> Job:
    try:
        video_id = str(UUID(request.video_id))
    except ValueError:
        raise HTTPException(422, "A valid video_id is required") from None
    video = video_for(db, video_id, lock=True)
    spec = MODELS.get(request.config.model)
    if not spec or not (cfg.weights_dir / spec[1]).is_file():
        raise HTTPException(422, "Selected model is unavailable")
    digest = sha256(cfg.weights_dir / spec[1])
    model = db.get(ModelVersion, request.config.model)
    if model is None:
        # Concurrent requests for different videos may register the same model.
        dialect = db.get_bind().dialect.name
        insert = pg_insert if dialect == "postgresql" else sqlite_insert
        db.execute(insert(ModelVersion).values(key=request.config.model, title=spec[0], filename=spec[1],
                                               sha256=digest).on_conflict_do_nothing(index_elements=["key"]))
    job = Job(id=str(uuid4()), video_id=video.id, model_key=request.config.model,
              model_sha256=digest, config=request.config.model_dump(mode="json"))
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


@app.get(f"{PREFIX}/jobs", response_model=list[JobOut])
def jobs(db: DB, limit: Annotated[int, Query(ge=1, le=100)] = 20,
         offset: Annotated[int, Query(ge=0)] = 0) -> list[Job]:
    return list(db.scalars(select(Job).join(Video).where(Video.deleted_at.is_(None))
                           .order_by(Job.created_at.desc(), Job.id.desc()).limit(limit).offset(offset)))


@app.get(f"{PREFIX}/jobs/{{key}}", response_model=JobOut)
def status(key: UUID, db: DB) -> Job:
    return job_for(db, key)


@app.get(f"{PREFIX}/jobs/{{key}}/results")
def results(key: UUID, db: DB) -> dict:
    return summary_for(db, key) | {"artifacts": list(ARTIFACTS)}


@app.api_route(f"{PREFIX}/jobs/{{key}}/artifacts/{{name}}", methods=["GET", "HEAD"])
def artifact(key: UUID, name: str, db: DB, download: bool = False) -> FileResponse:
    summary_for(db, key)
    if name not in ARTIFACTS:
        raise HTTPException(404, "Artifact was not found")
    path = result_path(cfg, str(key)) / name
    if not path.is_file():
        raise HTTPException(404, "Artifact was not found")
    return FileResponse(path, media_type=ARTIFACTS[name], filename=name, headers={"Cache-Control": "no-store"},
                        content_disposition_type="attachment" if download else "inline")


@app.get(f"{PREFIX}/analytics/summary")
def summaries(db: DB) -> dict:
    rows = list(db.execute(select(Summary.data, Job.video_id).join(Job).join(Video)
                           .where(Video.deleted_at.is_(None))))
    cats: Counter = Counter()
    dirs: Counter = Counter()
    for data, _ in rows:
        cats.update(data["by_class"])
        dirs.update(data["by_direction"])
    return {"processed_videos": len({key for _, key in rows}), "completed_jobs": len(rows),
            "counted": sum(data["counted"] for data, _ in rows),
            "detections": sum(data["detections"] for data, _ in rows),
            "processed_frames": sum(data["processed_frames"] for data, _ in rows),
            "processing_seconds": sum(data["processing_seconds"] for data, _ in rows),
            "by_class": dict(cats), "by_direction": dict(dirs)}


@app.get(f"{PREFIX}/analytics/timeseries")
def trend(job_id: UUID, db: DB) -> list[dict]:
    return summary_for(db, job_id)["timeseries"]


@app.get(f"{PREFIX}/analytics/vehicles")
def vehicles(job_id: UUID, db: DB, limit: Annotated[int, Query(ge=1, le=1000)] = 100,
             offset: Annotated[int, Query(ge=0)] = 0, category: str | None = None) -> list[dict]:
    summary_for(db, job_id)
    query = select(VehicleTrack).where(VehicleTrack.job_id == str(job_id))
    if category:
        query = query.where(VehicleTrack.category == category)
    tracks = db.scalars(query.order_by(VehicleTrack.track_id).limit(limit).offset(offset))
    return [{"id": item.track_id, "category": item.category, "first_s": item.first_s,
             "last_s": item.last_s} for item in tracks]


@app.get(f"{PREFIX}/analytics/crossings")
def crossings(job_id: UUID, db: DB, limit: Annotated[int, Query(ge=1, le=1000)] = 100,
              offset: Annotated[int, Query(ge=0)] = 0) -> list[dict]:
    summary_for(db, job_id)
    query = select(CountingEvent).where(CountingEvent.job_id == str(job_id))
    events = db.scalars(query.order_by(CountingEvent.timestamp, CountingEvent.id).limit(limit).offset(offset))
    return [{"id": item.track_id, "category": item.category, "line": item.line, "direction": item.direction,
             "timestamp": item.timestamp} for item in events]


@app.get(f"{PREFIX}/experiments")
def experiments(db: DB) -> list[dict]:
    return [{"key": item.key, "sha256": item.sha256} | item.evidence
            for item in db.scalars(select(Experiment).order_by(Experiment.key))]
