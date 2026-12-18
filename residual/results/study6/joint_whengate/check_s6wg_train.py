"""Study 6 joint model with the teammate's three training gates: health check after each A<X>1000h run (CPU, read-only on
the run folder; writes <run_dir>/check_s6wg_train.json). DESIGN_joint_whengate_20261215.md section 2.7.
= what check_s6h_train applies to an A1000h run (its A1000h branch repeated here, as check_s6tg_train does):
  results/study6/train_a900/check_s6a_train.check (all items) + highwall_config + wall_height_above_0p14 + ckpt_1000k (not smoke)
plus the training-gate items, from config.yaml when_gate and logs/train_gate.jsonl:
  when_gate_config      config when_gate == run_s6wg_train.when_gate(arm of the name, smoke, the config's warm-up)
  when_gate_rows        one row per training chunk (env_steps 0, 256, ... < the final env_steps), 16 values per list, every
                        a_mean / a_std finite (no null), n_critic never decreasing
  when_gate_phase       Q / U: phase "bootstrap" exactly where n_critic == 0, the first "gate" row at first_update_env_steps;
                        L / F / M: phase "bootstrap" exactly where env_steps < handoff_step; both phases present; coverage all false
                        on bootstrap rows
  when_gate_rule        confident == the arm's rule recomputed from a_mean, a_std on every row; gate rows: Q / U on ==
                        confident and no coverage; L / F / M on == confident | coverage and coverage only where not confident
  when_gate_coverage    L / F / M only: coverage share of the rejected gate decisions within 4 binomial standard errors of 0.20
  buffer_off_rows_zero  the final checkpoint's buffer: rows = 16 x chunks and the rows with a_r == 0 exactly == the off
                        decisions of the log
The open share is reported, not checked: a rule that keeps the residual mostly off is a result, not a fault.
Prints one line ending in "ok" (the JSON goes to the file); exit 0, else the frozen check's exit code (3 / 4) or 5.
usage (repo root): PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= <lerobot_so101 python> \
    results/study6/joint_whengate/check_s6wg_train.py <run_dir>
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import json  # noqa: E402

sys.path.insert(0, str(HERE))
import run_s6wg_train as W  # noqa: E402
import check_s6h_train as CH  # noqa: E402  (results/study6/highwall_train, on sys.path via run_s6wg_train)

H = W.H
COV_SIGMAS = 4


def gate_items(rows, final_steps, cfg_gate, arm, smoke, warmup):
    """the when_gate_* items (module docstring) -> (items, summary)."""
    keys = ("stage", "on", "confident", "coverage", "a_mean", "a_std")
    shape = all(len(r[k]) == W.N_ENV for r in rows for k in keys)
    finite = shape and all(v is not None for r in rows for k in ("a_mean", "a_std") for v in r[k])
    want = W.when_gate(arm, smoke, warmup)
    nc = [r["n_critic"] for r in rows]
    if arm in W.FLOOR_ARMS:
        boot = [r["env_steps"] < want["handoff_step"] for r in rows]
    else:
        boot = [n == 0 for n in nc]
    gate = [r for r, b in zip(rows, boot) if not b]
    first_gate = gate[0]["env_steps"] if gate else None
    phase_ok = bool(gate) and any(boot) and all(r["phase"] == ("bootstrap" if b else "gate") for r, b in zip(rows, boot)) \
        and all(not any(r["coverage"]) for r, b in zip(rows, boot) if b)
    if arm not in W.FLOOR_ARMS:
        phase_ok = phase_ok and first_gate == want["first_update_env_steps"]
    rule_ok = finite and all(r["confident"] == W.confident(arm, r["a_mean"], r["a_std"]).tolist() for r in rows)
    flat = lambda k: [v for r in gate for v in r[k]]  # noqa: E731
    on, conf, cov = flat("on"), flat("confident"), flat("coverage")
    if arm in W.FLOOR_ARMS:
        rule_ok = rule_ok and all(o == (c or v) and not (c and v) for o, c, v in zip(on, conf, cov))
    else:
        rule_ok = rule_ok and on == conf and not any(cov)
    n, rej = len(on), sum(not c for c in conf)
    items = {"when_gate_config": cfg_gate == want,
             "when_gate_rows": [r["env_steps"] for r in rows] == list(range(0, final_steps, W.CHUNK_STEPS)) and finite
             and nc == sorted(nc),
             "when_gate_phase": phase_ok, "when_gate_rule": rule_ok}
    cov_share = sum(cov) / rej if rej else None
    if arm in W.FLOOR_ARMS:
        tol = COV_SIGMAS * (W.L_FLOOR * (1 - W.L_FLOOR) / rej) ** 0.5 if rej else None
        items["when_gate_coverage"] = rej > 0 and abs(cov_share - W.L_FLOOR) <= tol
    off = sum(not o for r in rows for o in r["on"]) if shape else None
    return items, {"rows": len(rows), "rows_bootstrap": sum(boot), "rows_gate": len(gate), "first_gate_env_steps": first_gate,
                   "gate_decisions": n, "open_share": sum(on) / n if n else None,
                   "confident_share": sum(conf) / n if n else None, "rejected": rej, "coverage_share_of_rejected": cov_share,
                   "off_decisions_all": off}


def buffer_off_rows(run, rows, off):
    """(ok, info): the final buffer's rows with a_r == 0 exactly vs the off decisions of the log."""
    from t1rl.rl.recovery import read_checkpoint_pair

    _, bs, path, _ = read_checkpoint_pair(Path(run) / "ckpt")
    n = min(bs["writes"], bs["w"].shape[0])
    zero = int((bs["w"][:n, W.W_DIM:] == 0).all(1).sum())
    info = {"model_path": str(path), "buf_writes": int(bs["writes"]), "buf_cap": int(bs["w"].shape[0]),
            "buf_rows_ar_zero": zero, "off_decisions": off}
    return bs["writes"] == n == W.N_ENV * len(rows) and zero == off, info


def check(run):
    import yaml

    run = Path(run)
    st = json.loads((run / "status.json").read_text())
    smoke = bool(st.get("smoke"))
    arm = W.arm_of(st["name"])
    W.patch(smoke, arm)
    import check_s6a_train as CK

    r = CK.check(run)
    cfg = yaml.safe_load((run / "config.yaml").read_text()) if (run / "config.yaml").exists() else {}
    hs = CH.wall_heights(run)
    r["items"]["highwall_config"] = (cfg.get("highwall_train") is True
                                     and ((cfg.get("training_conditions") or {}).get("f5b") or {}).get("wall_height") == list(H.WALL_NEW))
    r["items"]["wall_height_above_0p14"] = max(hs, default=0.0) > H.WALL_OLD[1]
    if not smoke:
        s = CK.CR.pick(r["checkpoints"], H.A1000_TOTAL)
        r["items"]["ckpt_1000k"] = s is not None and s < H.A1000_TOTAL + CK.EVERY
        r["ckpt_1000k"] = s
    r["wall_height"] = {"n": len(hs), "min": min(hs, default=None), "max": max(hs, default=None)}

    p = run / "logs/train_gate.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    final = (st.get("counters") or {}).get("env_steps", -1)
    warmup = (cfg.get("dsrl") or {}).get("warmup_decisions", -1)
    items, summ = gate_items(rows, final, cfg.get("when_gate"), arm, smoke, warmup)
    r["items"].update(items)
    r["when_gate"] = summ
    if r["items"]["complete"] and summ["off_decisions_all"] is not None:
        r["items"]["buffer_off_rows_zero"], r["buffer"] = buffer_off_rows(run, rows, summ["off_decisions_all"])
    else:
        r["items"]["buffer_off_rows_zero"] = False
    r["exit"] = CK.CR.EXIT[r["kind"]] or (0 if all(r["items"].values()) else 5)
    r["pass"] = r["exit"] == 0
    return r


if __name__ == "__main__":
    r = check(sys.argv[1])
    Path(sys.argv[1], "check_s6wg_train.json").write_text(json.dumps(r, indent=1) + "\n")
    bad = [k for k, v in r["items"].items() if not v]
    print(f"check_s6wg_train {r['name']}: exit {r['exit']}, " + (f"failed {bad}" if bad else "ok"))
    sys.exit(r["exit"])
