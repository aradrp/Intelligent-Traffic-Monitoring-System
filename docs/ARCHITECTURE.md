# Architecture and operations

## Media and vision

PyAV decodes the video stream in presentation order and supplies presentation timestamps. OpenCV works on decoded BGR frames for enhancement and drawing. YOLO11n returns boxes, confidence and one of four mapped classes. Matching consumes separate detections from the same detector interface and can run ByteTrack or BoT-SORT. The default BoT-SORT configuration uses the association and state model with appearance re-identification and global motion compensation disabled. Set `motion_compensation` for BoT-SORT when the camera pans or shakes. A track enters the output once one of its boxes reaches `confidence`, and its later low-score boxes are then kept for counting. Separate trackers are created per video. ByteTrack and BoT-SORT association can retain an identity over short occlusions. A new identity may represent a previously visible vehicle.

With line endpoints A and B, the sign of the 2-D cross product `(B - A) × (anchor - A)` identifies the side. Divide by line length for the signed pixel distance. The counter waits for a stable side beyond a hysteresis band, interpolates the transition, checks the finite segment, and deduplicates by track, line and direction. Track classes use accumulated votes. A long observation gap or a first appearance inside the band does not trigger a crossing.

ROI vehicle presence uses track anchors. Occupancy is the union of vehicle-box intersections with the rectangular ROI divided by the ROI area. The union avoids overcounting overlapping boxes. Bucket values are sample means. Rates are crossings per minute, normalized by the actual span of the final bucket. These are image coordinates. Camera calibration would be necessary for speed or vehicles/km.

Input is streamed and frames are buffered in configurable inference batches. The trail shown on a frame holds at most 25 positions per ID. Per-frame boxes are serialized to JSONL while frames are released. The result MP4 uses H.264, faststart and input-derived timestamps. Frame stride reduces inference frequency and is evaluated on recorded clips. Stage timing identifies decode, preprocessing, inference, association and render/encode time.

## Database

| Table | Purpose |
| --- | --- |
| `videos` | UUID, display name, media metadata and retention tombstone |
| `model_versions` | Allow-listed model identity and a recorded checkpoint SHA-256 |
| `jobs` | Video relation, immutable configuration, expected model hash, status and progress |
| `vehicle_tracks` | Composite key of job and track ID, class, first and last seen times |
| `counting_events` | Uniqueness of job, track, line and direction; time index per job |
| `analytics` | Job summary, ordered aggregation buckets and stage timings |
| `experiments` | Validated published evidence, evidence-file hash and settings |

Large data stay on disk. PostgreSQL handles persistent state, foreign keys and atomic publication of each completed analysis. SQLite supports a local single-worker setup and isolated tests.

## Jobs and files

The API commits a job and responds before processing begins. A separate worker claims queued records, writes progress and stages each job in a partial directory. On success the worker renames the artifact directory and commits analytics, tracks, events and the completed state in one database transaction. Only completed jobs expose result files.

One worker owns a file lock in the configured shared storage directory. On startup it recovers jobs that previously ran, subject to the configured attempts limit. An interrupted attempt is rerun from the first frame. Failed deterministic processing records a sanitized message and requires a fresh job submission. Share exactly one storage volume between the API and worker. Multiple independent hosts require an alternative shared-storage and queue design.

Uploads are checked for allowed containers, size, video stream, frame dimensions and duration. The worker also applies decoded media limits. Original filenames are presentation metadata. Disk paths use server-generated UUIDs and downloads are restricted to an artifact allow-list. A user deletion creates a tombstone. The retention worker hides tombstoned records from queries and deletes their files and database rows. Interrupted cleanup is retried.

The deployment is designed for a trusted local operator. Public use would require authentication, authorization, encrypted transport and an isolated decoder environment. The API does not expose uploaded originals.

## Configuration

| Setting | Purpose |
| --- | --- |
| `TRAFFIC_DATABASE_URL` | SQLAlchemy PostgreSQL or SQLite connection |
| `TRAFFIC_STORAGE` | Uploads, artifacts and worker lock |
| `TRAFFIC_WEIGHTS_DIR` | Local allow-listed checkpoint files |
| `TRAFFIC_RESEARCH_DIR` | Published experiment JSON files |
| `TRAFFIC_DEVICE` | `auto`, `cpu` or CUDA device index |
| `TRAFFIC_CORS` | Comma-separated permitted browser origins |
| `TRAFFIC_MAX_UPLOAD_MB` | Maximum accepted file size |
| `TRAFFIC_MAX_VIDEO_MINUTES` | Duration limit enforced during ingest and decoding |
| `TRAFFIC_MAX_VIDEO_PIXELS` | Per-frame pixel limit |
| `TRAFFIC_RETENTION_DAYS` | Age after which inactive videos and results are deleted |
| `TRAFFIC_WORKER_ATTEMPTS` | Retry limit for interrupted jobs |

Tracked IDs are scoped to one job. The dashboard counts crossing events over completed jobs, so analyzing the same source twice contributes two independent sets of events.
