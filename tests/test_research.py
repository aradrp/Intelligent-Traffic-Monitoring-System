import json
import random

import numpy as np
import pytest

from training.evaluate import ap_for, confusion, target_for, totals
from training.mot import metric_input
from training.prepare import prepare
from training.selection import choose, group_for
from vision.track import Track

pytest.importorskip("trackeval")


def test_selection_is_deterministic_and_group_disjoint():
    data = [
        {"name": f"{i}-clip{j}.jpg", "attributes": {"timeofday": light}}
        for i in range(8) for j, light in enumerate(("daytime", "night"))
    ]
    rng = random.Random(42)
    first = choose(data, 2, rng, set(), True)
    groups = {group_for(row, True) for row in first}
    second = choose(data, 2, rng, groups, True)
    assert not groups.intersection(group_for(row, True) for row in second)
    assert choose(data, 2, random.Random(42), set(), True) == first


def test_metrics_perfect_detection_and_wrong_class():
    gt = [{"box": [4, 5, 12, 16], "category": 0, "crowd": False}]
    pred = np.array([[4, 5, 12, 16, .9, 0]], dtype=float)
    assert ap_for([pred], [target_for(gt)])["map5095"] == pytest.approx(1)
    assert totals(confusion(pred, gt, .25)).tolist() == [1, 0, 0]
    wrong = pred.copy()
    wrong[:, 5] = 1
    assert totals(confusion(wrong, gt, .25)).tolist() == [0, 1, 1]


def test_real_track_metrics_perfect():
    from trackeval.metrics import CLEAR, HOTA, Identity

    gt = [[Track(44, (1, 1, 30, 30), .9, 0)] for _ in range(4)]
    pred = [[Track(8, (1, 1, 30, 30), .9, 0)] for _ in range(4)]
    data = metric_input(gt, pred)
    assert HOTA().eval_sequence(data)["HOTA"].mean() == pytest.approx(1)
    assert Identity({"PRINT_CONFIG": False}).eval_sequence(data)["IDF1"] == pytest.approx(1)
    result = CLEAR({"PRINT_CONFIG": False}).eval_sequence(data)
    assert result["IDSW"] == 0 and result["MOTA"] == pytest.approx(1)


def test_prepare_rejects_stale_files_that_would_leak_into_yolo_training(tmp_path):
    annotations = tmp_path / "labels.json"
    annotations.write_text(json.dumps([
        {"name": f"{i}-{light}.jpg", "attributes": {"timeofday": light}}
        for i in range(8) for light in ("daytime", "night")
    ]), encoding="utf-8")
    output = tmp_path / "prepared"
    stale = output / "images/train/old.jpg"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old sample")
    config = {"seed": 42, "group_by_filename_prefix": True,
              "sources": {"dataset": {"images": str(tmp_path), "labels": str(annotations)}},
              "splits": {split: {"source": "dataset", "per_lighting": 1} for split in ("train", "val", "test")}}
    with pytest.raises(ValueError, match="contains stale files"):
        prepare(config, output)
