"""Generate a synthetic fixture or encode a local frame sequence as browser-playable MP4."""

import argparse
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np


def synthetic(index: int, length: int) -> np.ndarray:
    image = np.full((360, 640, 3), (31, 45, 38), dtype=np.uint8)
    image[:, 154:486] = (54, 54, 54)
    for x in (160, 480):
        cv2.line(image, (x, 0), (x, 359), (170, 167, 147), 3)
    for y in range(0, 360, 52):
        cv2.line(image, (320, y), (320, y + 25), (160, 157, 149), 3)
    t = index / max(1, length - 1)
    for x, y, color in [(240, int(-25 + 410*t), (108, 176, 232)),
                        (400, int(385 - 410*t), (200, 149, 99))]:
        cv2.rectangle(image, (x - 19, y - 30), (x + 19, y + 30), color, -1)
        cv2.rectangle(image, (x - 14, y - 18), (x + 14, y + 14), (72, 83, 88), -1)
    cv2.putText(image, "SYNTHETIC FIXTURE", (11, 29), cv2.FONT_HERSHEY_SIMPLEX, .48, (235, 235, 235), 1)
    return image


def make(output: Path, sequence: Path | None = None, frames: int = 120, fps: int = 20) -> None:
    output.parent.mkdir(exist_ok=True, parents=True)
    files = None if sequence is None else sorted(sequence.glob("*.jpg"))[:frames]
    if files is not None and not files:
        raise ValueError("The source sequence contains no JPEG files")
    images = (synthetic(i, frames) for i in range(frames)) if files is None else (cv2.imread(str(p)) for p in files)
    with av.open(str(output), "w", options={"movflags": "+faststart"}) as out:
        stream = out.add_stream("libx264", rate=Fraction(fps))
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20", "preset": "fast"}
        for i, image in enumerate(images):
            if image is None:
                raise ValueError("Unreadable source frame")
            height, width = image.shape[:2]
            if i == 0:
                stream.width, stream.height = width + width % 2, height + height % 2
            image = cv2.copyMakeBorder(image, 0, height % 2, 0, width % 2, cv2.BORDER_CONSTANT)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image.astype(np.uint8, copy=False),
                                                                   format="bgr24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sequence", type=Path)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()
    if args.frames < 1 or args.fps < 1:
        parser.error("Frame count and frame rate must be positive")
    make(args.output, args.sequence, args.frames, args.fps)
