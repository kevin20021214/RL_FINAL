import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_hard_f5b_is_union_superset_and_changes_only_reset_distribution():
    original = yaml.safe_load((ROOT / "residual/configs/env.yaml").read_text())
    hard = yaml.safe_load((ROOT / "residual/configs/env_hard_f5b.yaml").read_text())
    f5b = json.loads((ROOT / "residual/results/study4/conds/f5b_dev_n120.json").read_text())

    original_rest = {key: value for key, value in original.items() if key != "init_distribution"}
    hard_rest = {key: value for key, value in hard.items() if key != "init_distribution"}
    assert hard_rest == original_rest

    old_ranges = original["init_distribution"]["ranges"]
    new_ranges = hard["init_distribution"]["ranges"]
    assert set(old_ranges) == set(new_ranges) == {
        "wall_y", "wall_height", "cup_x", "cup_clearance"
    }
    for key, (lo, hi) in new_ranges.items():
        values = [float(condition[key]) for condition in f5b["conditions"]]
        assert lo <= old_ranges[key][0] <= old_ranges[key][1] <= hi
        assert lo <= min(values) <= max(values) <= hi


def test_f5b_frozen_file_identity():
    import hashlib

    path = ROOT / "residual/results/study4/conds/f5b_dev_n120.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718"
    )
