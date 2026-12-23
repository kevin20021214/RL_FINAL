"""Study 6 joint training with a training-time gate, analysis (CPU).
Descriptive, uncorrected.

Reads the 10 new shards runs/study6/joint_traingate/eval/det/A900_s<k>_r<r>/ and, as reference, the A1000h shards of the
high-wall evaluation runs/study6/highwall_eval/test/JG/det/A900_s<k>_r<r>/ (same evaluator eval_s6j.run, same 240 items, same
env seeds), each through analyze_s6j.read_mode (status complete, every termination_mismatch 0, pinned conds sha256, smoke false,
eval json / dec_log sha256 == status.json, episode ids == the test file's) plus: status model / block / rep / env_seed, and
status checkpoint == the AG1000h_s<k> pin (CKPT_PINS_s6tg.json) resp. the A1000h_s<k> p1000k pin (highwall_eval/CKPT_PINS.json).
Unit = per model the mean strict-success rate of its 2 repeats. Writes runs/study6/joint_traingate/analysis_s6tg.json:
  cells A/on (甲), A/lcb05 (乙), AG/on (丙), AG/lcb05 (丁): counts per model and repeat, pooled;
  Q1 丙 - 甲: independent trainings, analyze_s6h.welch (the high-wall analysis' method for two independent groups of 5
     trainings); verdict: interval excludes 0 -> 有效果（正/負）, else 看不出效果; same-seed differences listed, not paired;
     丁 - 甲 numbers only (Welch), no verdict;
  Q2 丁 - 丙 paired by model (analyze_s6f.paired, t(4)), analyze_s6j.verdict (interval excludes 0 and >= 4 of 5 same sign);
     乙 - 甲 next to it;
  evaluation gate (lcb05 rows, both groups): open share pooled and by stage, first 2 decisions after the grasp both open,
     flip rate (analyze_s6g.gate_stats);
  training gate: from runs/study6/joint_traingate/train/AG1000h_s<k>/logs/train_gate.jsonl, open / forced / pass-by-advantage
     share per 100,000-step bin, by stage group (stage 0-1, stage 2-4, all);
  failures: outcome counts and the furthest stage of failed episodes per cell.
--smoke: structure of the smoke shard runs/study6/joint_traingate/eval_smoke/det/A900_s1_r1 only.

Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/joint_traingate/analyze_s6tg.py [--smoke]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import json  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/highwall_eval"))
sys.path.insert(0, str(ROOT / "results/study6/gate_redesign"))
sys.path.insert(0, str(HERE))
import analyze_s6g as AGs  # noqa: E402
import analyze_s6h as AH  # noqa: E402
import eval_s6tg as E  # noqa: E402

AJ, AN, SJ = AGs.AJ, AGs.AN, E.SJ
NEW_ROOT = ROOT / E.OUT_REL[False] / "det"
REF_ROOT = ROOT / "runs/study6/highwall_eval/test/JG/det"
REF_PINS = ROOT / "results/study6/highwall_eval/CKPT_PINS.json"
SMOKE_SHARD = ROOT / E.OUT_REL[True] / "det/A900_s1_r1"
TRAIN_ROOT = ROOT / "runs/study6/joint_traingate/train"
OUT_ROOT = ROOT / "runs/study6/joint_traingate"
SEEDS, REPS, MODES = E.SEEDS, E.REPS, SJ.MODES
GROUPS = ("A", "AG")
CELLS = {("A", "always_on"): "甲", ("A", "lcb05"): "乙", ("AG", "always_on"): "丙", ("AG", "lcb05"): "丁"}
STAGE_GROUPS = {"lt2": "階段 0–1（還沒抬過牆頂）", "ge2": "階段 2–4（抬過牆頂之後）", "all": "全部"}
BIN = 100000


def pin_of(group: str, k: int, ref_pins: Path = REF_PINS, new_pins: Path = ROOT / E.PINS_REL) -> dict:
    if group == "AG":
        (c,) = E.load_pins(new_pins)[f"AG1000h_s{k}"]
    else:
        (c,) = [c for c in json.loads(Path(ref_pins).read_text())["ckpts"][f"A1000h_s{k}"] if c["tag"] == "p1000k"]
    return {x: c[x] for x in E.CK_KEYS}


def read_group(root: Path, group: str, csha: str, ids: list, **pins) -> dict:
    """{(mode, k): [(eps, dec_log) of r1, r2]}, every shard checked (module docstring)."""
    data = {}
    for k in SEEDS:
        want = pin_of(group, k, **pins)
        for r in REPS:
            sdir = root / f"A900_s{k}_r{r}"
            st = json.loads((sdir / "status.json").read_text())
            assert (st["model"], st["block"], st["rep"], st["env_seed"]) == (f"A900_s{k}", "det", r, SJ.env_seed("det", k, r)), sdir
            assert st["checkpoint"] == want, f"{sdir}: checkpoint != the {group} pin"
            for mode in MODES:
                data.setdefault((mode, k), []).append(AJ.read_mode(sdir, mode, csha, ids))
    return data


def welch_verdict(w: dict) -> str:
    lo, hi = w["ci95"]
    return "有效果（正）" if lo > 0 else "有效果（負）" if hi < 0 else "看不出效果"


def train_gate(train_root: Path = TRAIN_ROOT) -> dict:
    """[on, forced, pass_by_adv, n] per 100,000-step bin and stage group, pooled over the 5 AG runs (health check passed,
    start step 100,000 asserted per run)."""
    import yaml

    bins = {}
    for k in SEEDS:
        run = train_root / f"AG1000h_s{k}"
        assert json.loads((run / "check_s6tg_train.json").read_text())["pass"] is True, f"{run}: health check not passed"
        start = yaml.safe_load((run / "config.yaml").read_text())["train_gate"]["start_step"]
        assert start == 100000, f"{run}: start step {start}"
        for line in (run / "logs/train_gate.jsonl").read_text().splitlines():
            row = json.loads(line)
            b = bins.setdefault(str(row["env_steps"] // BIN), {g: [0, 0, 0, 0] for g in STAGE_GROUPS})
            for s, on, f, p in zip(row["stage"], row["on"], row["forced"], row["pass_by_adv"]):
                for g in ("lt2" if s < 2 else "ge2", "all"):
                    c = b[g]
                    c[0], c[1], c[2], c[3] = c[0] + on, c[1] + f, c[2] + p, c[3] + 1
    return {"bin_steps": BIN, "bins": dict(sorted(bins.items(), key=lambda kv: int(kv[0]))), "start_step": 100000}


def analyze(new_root: Path = NEW_ROOT, ref_root: Path = REF_ROOT, train_root: Path = TRAIN_ROOT, **pins) -> dict:
    conds, cpath, csha = SJ.load_conds(False)
    ids = [int(c["id"]) for c in conds]
    data = {"A": read_group(ref_root, "A", csha, ids, **pins), "AG": read_group(new_root, "AG", csha, ids, **pins)}
    cells = {}
    for (g, mode), lab in CELLS.items():
        d = data[g]
        counts = [[sum(x["outcome"] == "strict" for x in eps) for eps, _ in d[mode, k]] for k in SEEDS]
        allep = [x for k in SEEDS for eps, _ in d[mode, k] for x in eps]
        c = {"label": lab, "counts": counts, "model_rate": [sum(n) / (len(ids) * len(n)) for n in counts],
             "pooled": [sum(map(sum, counts)), len(allep)], **AN.failures(allep)}
        if mode == "lcb05":
            c["gate"] = AGs.gate_stats([p for k in SEEDS for p in d[mode, k]])
        cells[f"{g}/{mode}"] = c
    rate = lambda key: cells[key]["model_rate"]  # noqa: E731
    q1 = AH.welch(rate("AG/always_on"), rate("A/always_on"))
    q1.update(verdict=welch_verdict(q1), same_seed_diffs=[a - b for a, b in zip(rate("AG/always_on"), rate("A/always_on"))])
    q2 = {}
    for g in GROUPS:
        p = AN.paired(rate(f"{g}/lcb05"), rate(f"{g}/always_on"))
        v, same = AJ.verdict(p)
        q2[g] = {**p, "verdict": v, "same_sign_models": same}
    return {"what": "S6 joint training with a training-time gate, analysis; "
                    "descriptive, uncorrected",
            "conds": {"path": cpath, "sha256": csha, "n": len(conds)}, "cells": cells,
            "q1_AG_on_minus_A_on": q1, "AG_gate_minus_A_on_numbers_only": AH.welch(rate("AG/lcb05"), rate("A/always_on")),
            "q2_gate_minus_on": q2, "train_gate": train_gate(train_root)}


def _pp(x: float) -> str:
    return f"{round(100 * x, 1) + 0.0:+.1f}"  # + 0.0: no "-0.0" from float noise


def _ci(c: list) -> str:
    return f"[{_pp(c[0])}, {_pp(c[1])}]"


def smoke(sdir: Path = SMOKE_SHARD, **pins) -> int:
    """Structure of the smoke shard: complete, smoke, model 1 r1 env_seed 1, 2 modes in order, mismatch 0, sha256s, ids,
    gate counts, checkpoint == the AG1000h_s1 pin."""
    conds, _, csha = SJ.load_conds(True)
    ids = [int(c["id"]) for c in conds]
    st = json.loads((sdir / "status.json").read_text())
    assert st["stopped"] == "complete" and st["termination_mismatch"] == 0 and st["smoke"] is True, sdir
    assert (st["model"], st["block"], st["rep"], st["env_seed"]) == ("A900_s1", "det", 1, 1), sdir
    assert st["conds"]["sha256"] == csha and st["enable_enhanced_determinism"] is False, sdir
    assert st["checkpoint"] == pin_of("AG", 1, **pins), f"{sdir}: checkpoint != the AG1000h_s1 pin"
    assert [e["mode_dir"] for e in st["modes"]] == list(MODES), sdir
    parts = []
    for e in st["modes"]:
        assert e["termination_mismatch"] == 0 and len(e["files"]) == 5, e["mode_dir"]
        for rel, h in e["files"].items():
            assert AN.sha256_file(sdir / rel) == h, f"{sdir / rel}: sha256 changed"
        mode = e["mode_dir"]
        (rel,) = [r for r in e["files"] if "/eval/eval_" in f"/{r}"]
        eps = json.loads((sdir / rel).read_text())["episodes"]
        dl = json.loads((sdir / mode / "dec_log.json").read_text())
        assert [int(x["cond"]) for x in eps] == ids, f"{mode}: episode ids"
        on_k, dec_n = SJ.gate_counts(dl, eps)
        assert (on_k, dec_n) == (e["on_k"], e["dec_n"]) and (mode == "lcb05" or on_k == dec_n), mode
        parts.append(f"{mode} {sum(x['outcome'] == 'strict' for x in eps)}/{len(eps)} strict, open {on_k}/{dec_n}")
    print("analyze_s6tg --smoke: structure ok; " + "; ".join(parts))
    return 0


def main(argv=None, out_root: Path = OUT_ROOT, smoke_dir: Path = SMOKE_SHARD, **kw):
    argv = sys.argv[1:] if argv is None else argv
    assert argv in ([], ["--smoke"]), "usage: analyze_s6tg.py [--smoke]"
    pins = {k: kw.pop(k) for k in ("ref_pins", "new_pins") if k in kw}
    if argv:
        return smoke(smoke_dir, **pins)
    a = analyze(**kw, **pins)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "analysis_s6tg.json").write_text(json.dumps(a, indent=1) + "\n")
    q1, q2 = a["q1_AG_on_minus_A_on"], a["q2_gate_minus_on"]["AG"]
    print(f"analyze_s6tg: Q1 AG on - A on {_pp(q1['diff'])} pp {_ci(q1['ci95'])} {q1['verdict']}; "
          f"Q2 AG gate - on {_pp(q2['mean'])} pp {_ci(q2['ci95'])} {q2['verdict']} -> {out_root / 'analysis_s6tg.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
