from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO

from vision.config import CLASSES

VEHICLES = {name: index for index, name in enumerate(CLASSES)}


def resolve_device(device: str) -> str:
    return ("0" if torch.cuda.is_available() else "cpu") if device == "auto" else device


class Detector:
    def __init__(self, weights: str | Path, device: str = "auto", half: bool = False):
        self.device = resolve_device(device)
        if self.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.half = half and self.device not in {"cpu", "mps"}
        self.model = YOLO(str(weights), task="detect")
        self.classes = {int(i): VEHICLES[name] for i, name in self.model.names.items() if name in VEHICLES}
        if not self.classes:
            raise ValueError("Model exposes none of the supported vehicle class names")

    def predict(self, frames: Sequence[np.ndarray], confidence: float, imgsz: int,
                max_det: int = 300) -> list[np.ndarray]:
        predictions = self.model.predict(
            source=list(frames), device=self.device, half=self.half, imgsz=imgsz,
            conf=confidence, iou=0.7, classes=list(self.classes), verbose=False,
            max_det=max_det, rect=False,
        )
        rows = []
        for result in predictions:
            if result.boxes is None:
                raise ValueError("Detector returned no bounding box result")
            data = result.boxes.data
            boxes = data.detach().cpu().numpy().copy() if isinstance(data, torch.Tensor) else data.copy()
            boxes[:, 5] = [self.classes[int(c)] for c in boxes[:, 5]]
            rows.append(boxes)
        return rows

    def synchronize(self) -> None:
        if self.device not in {"cpu", "mps"} and torch.cuda.is_available():
            torch.cuda.synchronize()

    def metadata(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "gpu": torch.cuda.get_device_name() if self.device not in {"cpu", "mps"} else None,
            "torch": torch.__version__,
            "half": self.half,
            "classes": [CLASSES[i] for i in self.classes.values()],
        }
