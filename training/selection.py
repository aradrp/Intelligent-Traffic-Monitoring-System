import random
from pathlib import Path


def group_for(frame: dict, prefix: bool) -> str:
    group = frame.get("videoName") or Path(frame["name"]).stem
    return group.split("-", maxsplit=1)[0] if prefix else group


def choose(frames: list[dict], count: int, rng: random.Random, excluded: set[str],
           prefix: bool) -> list[dict]:
    selected = []
    taken = set(excluded)
    for lighting in ("daytime", "night"):
        ordered = sorted((frame for frame in frames if frame.get("attributes", {}).get("timeofday") == lighting),
                         key=lambda frame: frame["name"])
        rng.shuffle(ordered)
        choices = []
        for frame in ordered:
            group = group_for(frame, prefix)
            if group in taken:
                continue
            taken.add(group)
            choices.append(frame)
            if len(choices) == count:
                break
        if len(choices) != count:
            raise ValueError(f"Need {count} {lighting} independent groups, found {len(choices)}")
        selected.extend(choices)
    return selected
