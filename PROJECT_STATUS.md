# Project status

## Delivery

TrafficScope is running locally with Docker Compose. The application and pilot research workflow have been verified. Expanded training and additional nighttime data remain future research.

| Phase | Delivered | Verification |
| --- | --- | --- |
| Architecture and environment | Project layout, configuration, CPU/CUDA setup | Python 3.12.2, Node 20.18.0, PyTorch 2.7.1+cu128 and RTX 4060 Laptop GPU verified |
| Vision pipeline | `vision/` with timestamped decoding, four transforms, YOLO11n, two trackers, line crossing and ROI metrics | Native CPU CLI processed 160 real night frames, produced 47 track IDs and counted five crossings at the configured line |
| Data and fine-tuning | Reproducible BDD100K acquisition and 700/200/500 preparation, eight-epoch training and checkpoint | Repeat preparation reproduced the manifest SHA-256. MLflow run `8e14e27655bb472086909926315800ff` is finished with eight epoch entries and checkpoint, results and configuration artifacts |
| Research | Controlled image comparisons, direct COCOeval audit, seven VisDrone MOT clips, counting error and qualitative inspection | 500 held-out images tested with both checkpoints under all four methods. Track and count evidence aligned across conditions. Reports and plots regenerated from saved predictions and metrics |
| Backend and database | FastAPI, Alembic, PostgreSQL 16, persistent queue, recovery, retention and restricted media access | PostgreSQL migration upgrade, downgrade and repeated upgrade passed in an isolated database. `alembic check` found no schema drift |
| Dashboard | React pages, upload, job progress, playback, artifacts, analytics and research registry | Real Chromium workflow exercised upload, BoT-SORT and gamma settings, H.264 playback and download, analytics, registry, and narrow viewport |
| Deployment and QA | Docker Compose, pytest, Vitest, Ruff, mypy, ESLint, strict TypeScript and GitHub Actions | 18 pytest and 4 Vitest tests passed. Lint, Python typing, frontend build, dependency check and Compose health passed |
| Portfolio | README, English research report, Persian guide, figures, dashboard captures and CV/interview text | Documentation links and generated evidence checked. Large dataset assets, checkpoints and local logs excluded from Git |

## Smoke-test receipts

- `python -m scripts.smoke runtime/visdrone-night.mp4 --url http://127.0.0.1:5173 --require-crossing` completed the Docker CPU baseline. It recorded 47 tracks and four crossings over 160 frames, with 13.84 processing FPS and a verified HTTP 206 video range.
- The browser ran a separate BoT-SORT and gamma job and downloaded its playable result. Screenshots are in `examples/`.
- `python -m scripts.smoke runtime/visdrone-night.mp4 --url http://127.0.0.1:5173 --model traffic-yolo11n --output runtime/smoke/finetuned` exercised the fine-tuned checkpoint through the same API. It tracked 30 vehicles and reported zero crossings for the configured line, and the output passed H.264 and HTTP 206 checks.
- The first training attempt produced a checkpoint. MLflow rejected parentheses in its metric keys. The repaired workflow was rerun end to end with eight epochs and a finished MLflow run.
- GitHub Actions configuration is included. Its constituent checks ran locally, and the workflow can run on GitHub after the repository is pushed.

## Evidence and scope

- [Research report](research/REPORT.md)
- [Measured tables](research/TABLES.md)
- [Reproduction commands](research/README.md)
- [Dataset acquisition](datasets/README.md)
- [Persian guide](docs/GUIDE_FA.md)

The detection study uses a locally held-out sample from BDD100K's labeled validation data. Tracking has six daytime clips and one real night clip. Speed and vehicles per kilometer require a calibrated scene. The Compose deployment is configured for a trusted local operator.
