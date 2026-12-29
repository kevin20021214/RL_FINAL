import hashlib
import json

import numpy as np
import pytest

from experiments._summary import STEP, breakdown
from experiments.summarize_evaluation import aggregate, collect
from experiments.summarize_training import complete_training_run


def test_evaluation_checks_seeds_and_conditions(tmp_path):
    path = tmp_path / "conditions.json"
    path.write_text(json.dumps({"conditions": [{"id": 7, "zone": "inner"}]}))
    run = tmp_path / "progressive_s1"
    folder = run / "always/eval"
    folder.mkdir(parents=True)
    status = dict(seed=1, source_group="RONLY-R0", policy_name="progressive",
                  gate_set="native_1m", gates={"always": {}}, step=STEP,
                  stopped="complete", termination_mismatch=0,
                  conditions=dict(n=1, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (run / "status.json").write_text(json.dumps(status))
    result = dict(summary=dict(n=1, success_strict=1, termination_mismatch=0),
                  episodes=[dict(cond=7, outcome="strict", length=12)])
    (folder / f"eval_{STEP:08d}.json").write_text(json.dumps(result))
    np.savez(folder / f"critic_gate_{STEP:08d}.npz", on=[1])
    rows, _, _ = collect(tmp_path, None, path, STEP, [1])
    assert aggregate(rows)["RONLY-R0"]["always"]["zone_inner"]["mean"] == 1
    with pytest.raises(ValueError, match="expected seeds"):
        collect(tmp_path, None, path, STEP, [1, 2])
    path.write_text("{}")
    with pytest.raises(ValueError, match="condition hash"):
        collect(tmp_path, None, path, STEP, [1])


def test_cross_gate_pairs_by_seed():
    rows = [dict(source_group="g", seed=seed, evaluation_gate=gate,
                 success_strict=success, gate_on=1)
            for seed, gate, success in [(2, "always", 0.5), (1, "mean", 0.75),
                                        (1, "always", 0.25), (2, "mean", 0.25)]]
    assert aggregate(rows)["g"]["mean"]["paired_success_delta_vs_always"] == [0.5, -0.25]


def test_training_rejects_duplicate_runs(tmp_path):
    for stamp in ("a", "b"):
        run = tmp_path / "progressive" / f"RONLY-R0_s1_{stamp}"
        run.mkdir(parents=True)
        (run / "config.yaml").write_text("group: RONLY-R0\nseed: 1\n")
        (run / "status.json").write_text(json.dumps(dict(
            stopped="complete", counters=dict(env_steps=STEP), nonfinite=0,
            termination_mismatch=0, eval_points=[1_000_000])))
    with pytest.raises(ValueError, match="multiple complete"):
        complete_training_run(tmp_path, "progressive", "RONLY-R0", 1)


def test_wall_bins_include_upper_bound():
    items = {i: {"wall_height": h} for i, h in enumerate([0.04, 0.06, 0.12, 0.14])}
    assert breakdown([0, 1, 1, 0], items) == {
        "wall_height_4-6cm": 0, "wall_height_6-8cm": 1, "wall_height_12-14cm": 0.5,
    }
