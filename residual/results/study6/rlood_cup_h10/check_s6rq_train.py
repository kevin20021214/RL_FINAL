"""Study 6 far-cup training on 10 cm walls: health check after each Aq / ALq / AFq run (CPU, read-only on the run folder; writes
<run_dir>/check_s6rq_train.json). DESIGN_rlood_cup_h10_20261218.md section 2.4.
= results/study6/rlood_cup/check_s6rc_train.check with the high-wall items replaced (its body repeated here for the new names
and ranges): results/study6/train_a900/check_s6a_train.check (all items) + ckpt_1000k (not smoke); gated runs also the
training-gate items of check_s6wg_train.gate_items with the run's arm (L or F) and buffer_off_rows (imported, unchanged).
Reset check, in memory: run_s6rq_train.patch sets F5B wall_height = (0.10, 0.10) and cup_x = (0.91, 1.05), so the frozen
check_s4b3.resets counts any reset outside these ranges as out of range (hard; wall height only as a range, 0.10 +- 5e-5) and
runs its KS test against U(0.91, 1.05) (cup_x only); check_s4b3.P_BRIDGE = 0 makes its bridge band [0, 0].
Replaced items (high-wall items of check_s6rc_train -> the 18 cm items of results/study6/joint_wall18/check_s6w_train with 0.10
in place of 0.18):
  wall10_config     config wall10_train true and training_conditions.f5b.wall_height == [0.10, 0.10]
  wall_height_0p10  every reset wall height of logs/episodes.jsonl within 5e-5 of 0.10, at least one reset
Kept from check_s6rc_train: cup_far_config (config cup_far_train == the s6rc value and training f5b cup_x == [0.91, 1.05]) and
cup_far_resets (at least one reset, none near, none in the bridge).
Prints one line ending in "ok"; exit 0, else the frozen check's exit code (3 / 4) or 5.
usage (repo root): PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= <lerobot_so101 python> \
    results/study6/rlood_cup_h10/check_s6rq_train.py <run_dir>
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
import run_s6rq_train as R  # noqa: E402
import check_s6wg_train as CW  # noqa: E402  (results/study6/joint_whengate, on sys.path via run_s6rq_train)

W, H, CH = R.W, R.H, CW.CH


def check_module(smoke: bool, name: str):
    """Patch for the run, then the frozen check module with the far-only bridge share."""
    R.patch(smoke, name)
    import check_s6a_train as CK

    CK.C3.P_BRIDGE = 0.0
    return CK


def check(run):
    import yaml

    run = Path(run)
    st = json.loads((run / "status.json").read_text())
    smoke, name = bool(st.get("smoke")), st["name"]
    arm = R.arm_of(name)
    CK = check_module(smoke, name)
    r = CK.check(run)
    cfg = yaml.safe_load((run / "config.yaml").read_text()) if (run / "config.yaml").exists() else {}
    f5b = (cfg.get("training_conditions") or {}).get("f5b") or {}
    hs = CH.wall_heights(run)
    r["items"]["wall10_config"] = cfg.get("wall10_train") is True and f5b.get("wall_height") == list(R.WALL10)
    r["items"]["wall_height_0p10"] = bool(hs) and all(abs(h - R.WALL10[0]) <= CH.TOL for h in hs)
    r["items"]["cup_far_config"] = cfg.get("cup_far_train") == R.CUP_FAR_CFG and f5b.get("cup_x") == list(R.CUP_FAR)
    rd = r["reset_distribution"]
    r["items"]["cup_far_resets"] = rd["n"] > 0 and rd["inner"] == 0 and rd["bridge"] == 0
    if not smoke:
        s = CK.CR.pick(r["checkpoints"], H.A1000_TOTAL)
        r["items"]["ckpt_1000k"] = s is not None and s < H.A1000_TOTAL + CK.EVERY
        r["ckpt_1000k"] = s
    r["wall_height"] = {"n": len(hs), "min": min(hs, default=None), "max": max(hs, default=None)}
    if arm:
        p = run / "logs/train_gate.jsonl"
        rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
        final = (st.get("counters") or {}).get("env_steps", -1)
        warmup = (cfg.get("dsrl") or {}).get("warmup_decisions", -1)
        items, summ = CW.gate_items(rows, final, cfg.get("when_gate"), arm, smoke, warmup)
        r["items"].update(items)
        r["when_gate"] = summ
        if r["items"]["complete"] and summ["off_decisions_all"] is not None:
            r["items"]["buffer_off_rows_zero"], r["buffer"] = CW.buffer_off_rows(run, rows, summ["off_decisions_all"])
        else:
            r["items"]["buffer_off_rows_zero"] = False
    r["exit"] = CK.CR.EXIT[r["kind"]] or (0 if all(r["items"].values()) else 5)
    r["pass"] = r["exit"] == 0
    return r


if __name__ == "__main__":
    r = check(sys.argv[1])
    Path(sys.argv[1], "check_s6rq_train.json").write_text(json.dumps(r, indent=1) + "\n")
    bad = [k for k, v in r["items"].items() if not v]
    print(f"check_s6rq_train {r['name']}: exit {r['exit']}, " + (f"failed {bad}" if bad else "ok"))
    sys.exit(r["exit"])
