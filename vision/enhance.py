"""Photometric transforms preserving frame geometry and using BGR uint8 input."""

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=32)
def gamma_table(gamma: float) -> np.ndarray:
    if not 0.1 <= gamma <= 5:
        raise ValueError("Gamma must be between 0.1 and 5")
    return np.rint(255 * (np.arange(256) / 255) ** gamma).astype(np.uint8)


class Enhancer:
    def __init__(self, method: str = "raw", gamma: float = 0.6, clip_limit: float = 2.0):
        if method not in {"raw", "equalize", "clahe", "gamma"}:
            raise ValueError(f"Unknown enhancement: {method}")
        self.method = method
        self.table = gamma_table(gamma) if method == "gamma" else None
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)) if method == "clahe" else None

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if self.method == "raw":
            return frame
        ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        luminance = ycc[:, :, 0]
        if self.clahe is not None:
            ycc[:, :, 0] = self.clahe.apply(luminance)
        elif self.table is not None:
            ycc[:, :, 0] = cv2.LUT(luminance, self.table)
        else:
            ycc[:, :, 0] = cv2.equalizeHist(luminance)
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
