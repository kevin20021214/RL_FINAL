"""Every file the code reads at run time is in the repo (a missing one fails only on the GPU)."""
import os

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_feature_probe_loads_and_maps_smolvla_output_to_960():
    from t1rl.vla import features, prefix

    raw = np.random.default_rng(0).standard_normal((2, prefix.FEAT_DIM), dtype=np.float32)  # mean + 32 grid tokens
    assert features.features_v1(raw).shape == (2, features.DIM) == (2, 960)


def test_configs_point_at_files_that_exist():
    for name in ["env.yaml", "sac.yaml", "study1.yaml", "study2.yaml"]:
        assert os.path.isfile(os.path.join(ROOT, "configs", name))
    for arm in os.listdir(os.path.join(ROOT, "configs", "arms")):
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "arms", arm)))
        if "phi_file" in cfg:
            assert os.path.isfile(os.path.join(ROOT, cfg["phi_file"])), arm
    for study in ["study1.yaml", "study2.yaml"]:
        assert os.path.isfile(os.path.join(ROOT, yaml.safe_load(open(os.path.join(ROOT, "configs", study)))["eval_conditions"]))
    for usd in ["assets/ikea_table/ikea_table.usdc", "assets/kalas_cup/kalas_cup.usdc", "scripts/env_vla.sh"]:
        assert os.path.isfile(os.path.join(ROOT, usd))
