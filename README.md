# TrafficScope
## Intelligent Traffic Monitoring System

TrafficScope processes an uploaded road video into a vehicle inventory, trajectories, directional crossing events, occupancy time series, and annotated H.264 video. A research workflow measures how luminance enhancement changes vehicle detection and multi-object tracking in annotated day and night data.

- **Video analysis** combines YOLO11n vehicle detection with ByteTrack or BoT-SORT, configurable counting lines, persistent job states and CPU/CUDA inference.
- **Traffic analytics** reports crossings by class and direction, crossing rates, vehicles inside an ROI and image-space occupancy. Exports include CSV and per-frame JSONL.
- **Research** measures four fixed preprocessing conditions, COCO AP and paired F1 uncertainty, separate MLflow fine-tuning, identity-based tracking and trajectory-derived counting error.
- **Dashboard** provides video upload, analysis settings, job progress, playable output, downloads and experiment evidence.

```mermaid
flowchart LR
  UI[React dashboard] --> API[FastAPI]
  API --> DB[(PostgreSQL)]
  API --> S[Local artifact storage]
  W[Durable worker] --> DB
  W --> S
  S --> P[PyAV timestamped decoding]
  P --> E[OpenCV luminance enhancement]
  E --> D[YOLO11n]
  D --> T[ByteTrack or BoT-SORT]
  T --> A[Traffic analytics and H.264 encoding]
  A --> S
  R[BDD100K and VisDrone offline experiments] --> DB
```

See [technical architecture](docs/ARCHITECTURE.md), [dataset acquisition and terms](datasets/README.md), [experiment commands](research/README.md), and [Persian project guide](docs/GUIDE_FA.md).

## Quick start with Docker

Run from the repository root. Docker Desktop or Docker Engine with Compose v2 is required. The provided images run inference on CPU. The native setup below uses CUDA when available.

```powershell
New-Item -ItemType Directory -Force weights
curl.exe -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o weights/yolo11n.pt
docker compose up --build -d
docker compose ps
```

On Linux, use `mkdir -p weights` and `curl -fL` in place of the first two PowerShell commands. Open [dashboard](http://localhost:5173) or [OpenAPI documentation](http://localhost:8000/docs). The API service runs Alembic and imports the published research evidence at startup.

For an uploaded video, choose **Video Analysis**, browse or drop a file, and position the yellow counting line. The advanced settings accept normalized coordinates, so the line can also be set numerically. Use **Start analysis**, then open the completed job to play or download its artifacts. Open **Traffic Analytics** for the time series and **Model Evaluation** for measured research results.

![TrafficScope dashboard after real smoke-test video analyses](examples/dashboard.png)

[Model Evaluation screenshot](examples/model-evaluation.png)

To stop the services and keep jobs and files on disk, run `docker compose down`.

## Windows native setup

Prerequisites are Python 3.11 or 3.12, Node 20.18+ or 22, and Docker Compose for PostgreSQL. A separate PostgreSQL installation also works with a matching connection URL. Tested commands use Python 3.12.

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r requirements.txt
Copy-Item .env.example .env
docker compose up -d postgres
& $python -m alembic upgrade head
& $python -m backend.import_experiments
npm.cmd --prefix frontend ci
```

For CPU installation use `https://download.pytorch.org/whl/cpu` for the PyTorch command. On Linux set `python=.venv/bin/python` and use `"$python"`, `cp`, and `npm`. The default configuration uses SQLite if no `.env` or database URL is present. PostgreSQL is the Compose and native documented configuration.

Open three terminals in the project root and run one command in each:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1
.\.venv\Scripts\python.exe -m backend.worker
npm.cmd --prefix frontend run dev
```

Set `TRAFFIC_DEVICE=cpu` in `.env` for CPU fallback. Check CUDA independently with `python -c "import torch; print(torch.cuda.is_available())"` using the activated project environment.

## CLI and demo

```powershell
.\.venv\Scripts\python.exe -m scripts.make_demo runtime/synthetic.mp4
.\.venv\Scripts\python.exe -m vision runtime/synthetic.mp4 runtime/demo --weights weights/yolo11n.pt --config configs/analysis.json
```

The synthetic fixture exercises upload, decoding, timestamp handling, and export. Its schematic vehicles are a test fixture for geometry. To exercise pretrained vehicle inference on a real annotated clip, use the local VisDrone demo generation command in [the dataset guide](datasets/README.md). Videos and checkpoints are stored locally.

## API

| Operation | Endpoint |
| --- | --- |
| Upload / delete source | `POST /api/v1/videos/upload`, `DELETE /api/v1/videos/{id}` |
| Submit / list | `POST /api/v1/jobs`, `GET /api/v1/jobs` |
| Status / results | `GET /api/v1/jobs/{id}`, `GET /api/v1/jobs/{id}/results` |
| Play / download | `GET /api/v1/jobs/{id}/artifacts/annotated.mp4?download=true` |
| Analytics | `GET /api/v1/analytics/{summary,timeseries,vehicles,crossings}` |
| Environment and evidence | `GET /api/v1/{health,models,experiments}` |

Submit `{"video_id":"<returned-id>","config":{"tracker":"botsort","enhancement":"clahe","imgsz":640}}`. Job-specific analytics endpoints accept `job_id` as a query parameter. The API also serves MP4 byte ranges for playback.

## Research and validation

The protocol fixes the detector, the per-image evaluation data, resolution and operating threshold during the preprocessing comparison. Fine-tuning has a separate experiment and a held-out comparison, and tracking uses annotated identities from an independent dataset. See [reproduction commands](research/README.md).

On 250 held-out BDD100K night images, CLAHE raised pretrained F1 from 0.3970 to 0.4190 at confidence 0.25. mAP@50:95 changed from 0.2143 to 0.2077. An eight-epoch fine-tune raised night F1 on raw images to 0.5552 and yielded macro AP of 0.1154. Seven separate VisDrone clips supported the identity-based tracking evaluation. [Research report](research/REPORT.md) · [Measured tables](research/TABLES.md) · [CV and MSc interview notes](docs/PORTFOLIO.md)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt -r requirements-research.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check backend vision training scripts tests
.\.venv\Scripts\python.exe -m mypy backend vision training scripts
npm.cmd --prefix frontend run lint
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
```

## Repository map

| Path | Responsibility |
| --- | --- |
| `vision/` | Enhancement, detection, association, analytics and video I/O |
| `backend/` | API, SQLAlchemy persistence, Alembic, job worker and evidence import |
| `frontend/` | React dashboard, charts and Vitest tests |
| `training/` | Acquisition, split preparation, training and evaluation |
| `research/` | English report, experiment summaries, plots and reproduction |
| `tests/`, `scripts/`, `docker/` | Automated checks, demos and deployment |

## Operating limits

Deployment binds to localhost by default. The application assumes a trusted local operator. Media files expire after the configured retention period or can be deleted after a job ends. Browser-playable results preserve video frame timestamps and omit source audio. Region occupancy describes pixel coverage. Physical speed and traffic density require camera calibration.

If a job cannot start, check the **Models** list and checkpoint path. If a job fails, check the worker log. If the PostgreSQL health check fails, run `docker compose logs postgres` and ensure port 55432 is free. The baseline checkpoint can be downloaded again from the official release. See [architecture and operations](docs/ARCHITECTURE.md) for recovery behavior.

## License and credits

Code is released under [AGPL-3.0](LICENSE), compatible with the project's use of the Ultralytics AGPL distribution. The data, annotations and weights are governed by their upstream terms. See the [Ultralytics license](https://www.ultralytics.com/license) and [dataset guide](datasets/README.md). Cite the BDD100K, VisDrone, ByteTrack, BoT-SORT and HOTA authors when discussing the experiments. The [citation file](CITATION.cff) describes this software.
