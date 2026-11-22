"""Fine-tune the detector and record the validation-selected checkpoint."""

import argparse
import csv
import json
import platform
from pathlib import Path
from time import perf_counter

import mlflow
import torch

import ultralytics
from training.common import sha256, write_json
from ultralytics import YOLO, settings
from vision.detect import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("data", type=Path, help="Prepared YOLO data.yaml")
    parser.add_argument("--weights", type=Path, default=Path("weights/yolo11n.pt"))
    parser.add_argument("--output", type=Path, default=Path("runtime/training"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    options = json.loads(args.config.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    tracking_path = args.output.resolve() / "mlflow.sqlite"
    mlflow.set_tracking_uri(f"sqlite:///{tracking_path.as_posix()}")
    mlflow.set_experiment("traffic-low-light-detector")
    settings.update({"mlflow": False, "sync": False, "tensorboard": False, "wandb": False})
    device = resolve_device(args.device)
    if device == "cpu":
        torch.set_num_threads(4)
    manifest = args.data.with_name("manifest.json")
    provenance = {"weights_sha256": sha256(args.weights), "dataset_sha256": sha256(manifest),
                  "device": device, "hardware": torch.cuda.get_device_name() if device != "cpu" else None,
                  "platform": platform.platform(), "torch": torch.__version__,
                  "ultralytics": ultralytics.__version__}
    with mlflow.start_run(run_name="yolo11n-fine-tune") as run:
        mlflow.log_params(options | provenance)
        start = perf_counter()
        model = YOLO(str(args.weights))
        model.train(data=str(args.data.resolve()), project=str(args.output.resolve()), name="yolo11n",
                    exist_ok=False, device=device, **options)
        trainer = model.trainer
        if trainer is None:
            raise RuntimeError("Ultralytics finished without an active trainer")
        best = Path(trainer.best)
        result_csv = Path(trainer.save_dir) / "results.csv"
        with result_csv.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                values = {key.strip().removesuffix("(B)"): float(value) for key, value in row.items()}
                epoch = int(values.pop("epoch"))
                mlflow.log_metrics(values, step=epoch)
        seconds = perf_counter() - start
        info = provenance | {"settings": options, "seconds": seconds,
                             "best": best.as_posix(), "best_sha256": sha256(best),
                             "mlflow_run": run.info.run_id, "results_csv": result_csv.as_posix()}
        mlflow.log_metric("training_seconds", seconds)
        mlflow.log_dict(info, "checkpoint.json")
        for artifact in (result_csv, Path(trainer.save_dir) / "args.yaml", best):
            mlflow.log_artifact(str(artifact))
        write_json(args.output / "latest.json", info)
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
