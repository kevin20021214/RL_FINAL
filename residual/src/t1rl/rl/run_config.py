"""Build and compare expanded run configuration before importing the simulator."""
import copy
import datetime
import json
from pathlib import Path

import yaml

from t1rl.rl.recovery import sha256
from t1rl.vla import features

# These affect process operation only. All unknown/new CLI options are immutable
# by default, including total/eval_every/ckpt_every/n_env/conds/max_conds/demos/dev.
OPERATIONAL_ARGS = frozenset({"resume", "max_hours", "exclusive_h", "interference", "crash_at"})


def build_config(root, main, args, method):
    root, main = Path(root), Path(main)
    arm = yaml.safe_load((root / "configs" / "arms" / f"{args.arm}.yaml").read_text())
    env = yaml.safe_load((root / "configs" / "env.yaml").read_text())
    cond_path = main / args.conds
    conditions = json.loads(cond_path.read_text())["conditions"]
    if len(conditions) != 100:
        raise ValueError("the frozen evaluation set must have 100 conditions")
    if method == "residual":
        conditions = conditions[:args.max_conds or None]
    cfg = {"run_id": f"{method}-{args.arm}-s{args.seed}-{datetime.date.today():%Y%m%d}{args.suffix}",
           "method": method, "arm": arm, "seed": args.seed, "N_total": args.total,
           "args": vars(args).copy(), "env": env,
           "phi": {"name": arm["phi"], "file": arm.get("phi_file"), "sha256": arm.get("phi_sha256")},
           "features": {"version": features.VERSION, "params_sha256": features.params_sha256()},
           "eval_conditions": {"path": args.conds, "sha256": sha256(cond_path)},
           "sft_ckpt": {"path": "checkpoints/sft_locked",
                        "model_sha256": sha256(main / "checkpoints/sft_locked/model.safetensors")}}
    cfg["budget_policy"] = {"occupied_upper_limit_h": 150.0, "poll_seconds": 60,
                            "stop_at": "next_train_or_eval_chunk", "paired_save": True, "auto_resume": False}
    if cfg["sft_ckpt"]["model_sha256"] != "f913c0b09aad2727756bc2d0174a02ed57e232c6d575986c9ab94774a1e658cd":
        raise ValueError("frozen SFT model hash mismatch")
    if method == "dsrl":
        cfg["dsrl_overrides"] = {} if args.init_alpha is None else {"init_alpha": args.init_alpha}
        cfg["sac"] = yaml.safe_load((root / "configs/sac.yaml").read_text())
        cfg["sac"]["dsrl"].update(cfg["dsrl_overrides"])
    else:
        path = root / "configs/residual.yaml"
        cfg.update(residual_cfg=yaml.safe_load(path.read_text()), residual_cfg_sha256=sha256(path),
                   demos={"path": args.demos, "sha256": sha256(args.demos)} if args.demos else None)
        cfg["eval_conditions"]["n"] = len(conditions)
    return cfg, conditions


def _comparable(cfg):
    cfg = copy.deepcopy(cfg)
    cfg.pop("run_id", None)  # Calendar date changes across a legitimate resume.
    for key in OPERATIONAL_ARGS:
        cfg.get("args", {}).pop(key, None)
    return cfg


def assert_resume_config(saved, actual):
    """Reject any scientific or data mismatch, with exact differing paths."""
    differences = []

    def visit(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(a.keys() | b.keys()):
                if key not in a or key not in b:
                    differences.append(path + key)
                else:
                    visit(a[key], b[key], path + key + ".")
        elif a != b:
            differences.append(path.rstrip("."))

    visit(_comparable(saved), _comparable(actual), "")
    if differences:
        raise ValueError("resume configuration differs before simulator launch: " + ", ".join(differences))
    actual["run_id"] = saved["run_id"]
    return actual
