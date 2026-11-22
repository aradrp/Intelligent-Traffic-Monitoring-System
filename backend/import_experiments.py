import json

from sqlalchemy.orm import Session

from backend.config import settings
from backend.db import Experiment, engine
from training.common import sha256


def main() -> None:
    with Session(engine()) as db:
        paths = sorted(settings().research_dir.glob("*.json"))
        for path in paths:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("kind") not in {"detection", "tracking", "training", "counting"}:
                continue
            db.merge(Experiment(key=path.stem, label=payload["name"], kind=payload["kind"],
                                sha256=sha256(path), evidence=payload))
        db.commit()
    print(f"Scanned {len(paths)} research result files")


if __name__ == "__main__":
    main()
