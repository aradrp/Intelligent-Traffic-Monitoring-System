"""Single durable worker per storage directory, with transactional result publication."""

import csv
import logging
import shutil
import time
from datetime import timedelta
from pathlib import Path

from filelock import FileLock, Timeout
from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from backend.config import settings
from backend.db import CountingEvent, Job, Summary, VehicleTrack, Video, engine, utcnow
from backend.storage import MODELS, result_path, source_path
from training.common import sha256
from vision.config import AnalysisConfig
from vision.video import process_video

log = logging.getLogger(__name__)


def reclaim() -> None:
    cfg = settings()
    with Session(engine()) as db:
        for job in db.scalars(select(Job).where(Job.state == "running")):
            retry = job.attempts < cfg.worker_attempts
            job.state = "queued" if retry else "failed"
            job.error = None if retry else "Worker interrupted repeatedly"
            job.progress = 0
        db.commit()


def claim() -> tuple[str, Path, AnalysisConfig, str] | None:
    cfg = settings()
    with Session(engine()) as db:
        job = db.scalar(select(Job).join(Video).where(Job.state == "queued", Video.deleted_at.is_(None))
                        .order_by(Job.created_at, Job.id).limit(1).with_for_update(skip_locked=True))
        if job is None:
            return None
        video = db.get_one(Video, job.video_id)
        value = (job.id, source_path(cfg, video.id, video.extension),
                 AnalysisConfig.model_validate(job.config), job.model_sha256)
        job.state = "running"
        job.attempts += 1
        job.progress = 0
        db.commit()
        return value


def rows(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def run_one() -> bool:
    cfg = settings()
    work = claim()
    if work is None:
        return False
    key, source, options, expected_digest = work
    final = result_path(cfg, key)
    temporary = final.with_name(f"{key}.partial")
    last = time.monotonic()

    def progress(value: float) -> None:
        nonlocal last
        if time.monotonic() - last >= .8:
            with Session(engine()) as db:
                db.execute(update(Job).where(Job.id == key).values(progress=value))
                db.commit()
            last = time.monotonic()

    try:
        model = cfg.weights_dir / MODELS[options.model][1]
        if sha256(model) != expected_digest:
            raise ValueError("Checkpoint changed after job submission")
        for target in (temporary, final):
            if target.exists():
                shutil.rmtree(target)
        summary = process_video(source, temporary, options, model, cfg.device, progress,
                                max_duration=cfg.max_video_minutes * 60,
                                max_pixels=cfg.max_video_pixels)
        # A process interruption before commit leaves orphaned files, replaced during recovery.
        temporary.replace(final)
        with Session(engine()) as db:
            db.add(Summary(job_id=key, data=summary))
            for row in rows(final / "vehicles.csv"):
                db.add(VehicleTrack(job_id=key, track_id=int(row["track_id"]), category=row["category"],
                                    first_s=float(row["first_s"]), last_s=float(row["last_s"])))
            for row in rows(final / "crossings.csv"):
                db.add(CountingEvent(job_id=key, track_id=int(row["track_id"]), category=row["category"],
                                     line=row["line"], direction=row["direction"],
                                     timestamp=float(row["timestamp"])))
            db.execute(update(Job).where(Job.id == key).values(state="completed", progress=1))
            db.commit()
        log.info("Completed job %s with %d frames", key, summary["processed_frames"])
    except Exception:
        log.exception("Job %s failed", key)
        for target in (temporary, final):
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
        with Session(engine()) as db:
            db.execute(update(Job).where(Job.id == key).values(
                state="failed", error="Video processing failed. Check the input, model and worker logs."
            ))
            db.commit()
    return True


def retain() -> None:
    cfg = settings()
    cutoff = utcnow() - timedelta(days=cfg.retention_days)
    with Session(engine()) as db:
        active = select(Job.id).where(Job.video_id == Video.id, Job.state.in_(["queued", "running"]))
        stale = select(Video).where(Video.created_at < cutoff, Video.deleted_at.is_(None), ~active.exists())
        for video in db.scalars(stale.with_for_update(skip_locked=True)):
            if not db.scalar(select(Job.id).where(Job.video_id == video.id,
                                                  Job.state.in_(["queued", "running"]))):
                video.deleted_at = utcnow()
        db.commit()
        for video in db.scalars(select(Video).where(Video.deleted_at.is_not(None))):
            try:
                source_path(cfg, video.id, video.extension).unlink(missing_ok=True)
                for key in list(db.scalars(select(Job.id).where(Job.video_id == video.id))):
                    for folder in (result_path(cfg, key), result_path(cfg, f"{key}.partial")):
                        if folder.exists():
                            shutil.rmtree(folder)
                db.execute(delete(Video).where(Video.id == video.id))
            except OSError:
                log.exception("Retention will retry cleanup for %s", video.id)
        db.commit()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    cfg = settings()
    cfg.storage.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(str(cfg.storage / ".worker.lock"), timeout=0):
            reclaim()
            next_retention = 0.0
            while True:
                if time.monotonic() >= next_retention:
                    retain()
                    next_retention = time.monotonic() + 30
                if not run_one():
                    time.sleep(0.5)
    except Timeout:
        raise SystemExit("A worker already owns this storage directory") from None


if __name__ == "__main__":
    main()
