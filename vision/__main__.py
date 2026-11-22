import argparse
import json
from pathlib import Path

from vision.config import AnalysisConfig
from vision.video import process_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a traffic video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = AnalysisConfig.model_validate_json(args.config.read_text()) if args.config else AnalysisConfig()
    print(json.dumps(process_video(args.video, args.output, config, args.weights, args.device), indent=2))


if __name__ == "__main__":
    main()
