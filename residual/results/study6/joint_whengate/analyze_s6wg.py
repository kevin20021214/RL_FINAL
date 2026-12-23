"""Study 6 joint model with the When-gate training rules, analysis (CPU).
Descriptive, uncorrected. Unit = one model (480 = 240 items x 2 repeats). Each arm is read on its own.

Reads, per arm X (Q, U, L, F, M): the 10 shards runs/study6/joint_whengate/eval/A<X>1000h_s<k>_r<r>/ (modes always_on, lcb05,
native), each through analyze_s6j.read_mode (status complete, every termination_mismatch 0, pinned conds sha256, smoke
false, eval json / dec_log sha256 == status.json, episode ids == the test file's) plus: status model / block / rep /
env_seed, checkpoint == the A<X>1000h_s<k> pin (CKPT_PINS_s6wg_<X>.json), modes in order, always_on open on every decision,
native dec_log rows recounted (on == the arm's rule on a_mean, a_std; scorer named). References through
analyze_s6tg.read_group: A1000h (high-wall shards, always_on + lcb05) and AG1000h (training-gate shards).
Reading rules (section 4):
  primary      arm always_on - A1000h always_on, Welch 95% (analyze_s6h.welch) -> 有差別（正）| 有差別（負）| 看不出差別;
  secondary A  native - always_on, paired by model, t(4), analyze_s6j.verdict -> 有效果（正）| 有效果（負）| 看不出效果;
  secondary B  lcb05 - always_on, same paired rule.
  Numbers only: arm always_on - AG1000h always_on (Welch); AG1000h lcb05 pooled; native - lcb05 (paired); residual-on share
  in training per 100,000-step bin (logs/train_gate.jsonl of the 5 runs) and at evaluation (lcb05, native; by stage);
  dev curves (logs/eval.jsonl of the training runs, with A1000h and AG1000h); models below 5%; failures.
--arm X: writes runs/study6/joint_whengate/analysis_s6wg_<X>.json.
no --arm: every arm whose pins file and 10 shards are complete, plus F - L and M - L per mode (Welch, numbers only)
  when both are complete: analysis_s6wg_all.json.
--arm X --smoke: structure of the smoke shard runs/study6/joint_whengate/eval_smoke/A<X>1000h_s1_r1 only.

Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/joint_whengate/analyze_s6wg.py [--arm Q|U|L|F|M] [--smoke]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/joint_traingate"))
sys.path.insert(0, str(HERE))
import analyze_s6tg as AT  # noqa: E402
import eval_s6wg as E  # noqa: E402

AJ, AN, AH, AGs, SJ, W = AT.AJ, AT.AN, AT.AH, AT.AGs, E.SJ, E.W
SEEDS, REPS, MODES, ARMS = E.SEEDS, E.REPS, E.MODES, tuple(W.ARMS)
NEW_ROOT = ROOT / E.OUT_REL[False]
SMOKE_ROOT = ROOT / E.OUT_REL[True]
TRAIN_ROOT = ROOT / "runs/study6/joint_whengate/train"
OUT_ROOT = ROOT / "runs/study6/joint_whengate"
AG_PINS = ROOT / AT.E.PINS_REL
DEV_REF = {"A1000h": ROOT / "runs/study6/highwall_train", "AG1000h": ROOT / "runs/study6/joint_traingate/train"}
BIN = 100000


def strict(eps: list) -> int:
    return sum(x["outcome"] == "strict" for x in eps)


def pin_of(arm: str, k: int, pins: Path | None = None) -> dict:
    (c,) = E.load_pins(arm, pins)[E.name(arm, k)]
    return {x: c[x] for x in E.CK_KEYS}


def check_native(dl: list, arm: str, where) -> None:
    """Every native row: mode, scorer, and on == the arm's rule on its a_mean, a_std (ddof 0; null -> not on)."""
    assert dl, where
    for x in dl:
        assert x["mode"] == "native" and x["scorer"] == W.ARMS[arm]["scorer"], where
        n = len(x["on"])
        assert len(x["a_mean"]) == len(x["a_std"]) == len(x["stage"]) == n, where
        nan = lambda v: [math.nan if y is None else y for y in v]  # noqa: E731
        assert x["on"] == W.confident(arm, nan(x["a_mean"]), nan(x["a_std"])).tolist(), f"{where}: native recount differs"


def check_shard(sdir: Path, arm: str, k: int, r: int, csha: str, ids: list, pins: Path | None, smoke=False) -> dict:
    """{mode: (eps, dec_log)} of one shard, checked (module docstring)."""
    st = json.loads((sdir / "status.json").read_text())
    assert (st["model"], st["block"], st["rep"], st["env_seed"]) == (f"A900_s{k}", "det", r, SJ.env_seed("det", k, r)), sdir
    assert st["checkpoint"] == pin_of(arm, k, pins), f"{sdir}: checkpoint != the {E.name(arm, k)} pin"
    assert [e["mode_dir"] for e in st["modes"]] == list(MODES), sdir
    if smoke:
        assert st["stopped"] == "complete" and st["termination_mismatch"] == 0 and st["smoke"] is True, sdir
        assert st["conds"]["sha256"] == csha and st["enable_enhanced_determinism"] is False, sdir
        out = {}
        for e in st["modes"]:
            assert e["termination_mismatch"] == 0 and len(e["files"]) == 5, e["mode_dir"]
            for rel, h in e["files"].items():
                assert AN.sha256_file(sdir / rel) == h, f"{sdir / rel}: sha256 changed"
            (rel,) = [x for x in e["files"] if "/eval/eval_" in f"/{x}"]
            eps = json.loads((sdir / rel).read_text())["episodes"]
            assert [int(x["cond"]) for x in eps] == ids, f"{sdir}: episode ids"
            out[e["mode_dir"]] = (eps, json.loads((sdir / e["mode_dir"] / "dec_log.json").read_text()))
    else:
        out = {m: AJ.read_mode(sdir, m, csha, ids) for m in MODES}
    for e in st["modes"]:
        eps, dl = out[e["mode_dir"]]
        on_k, dec_n = SJ.gate_counts(dl, eps)
        assert (on_k, dec_n) == (e["on_k"], e["dec_n"]) and (e["mode_dir"] != "always_on" or on_k == dec_n), sdir
    check_native(out["native"][1], arm, sdir)
    return out


def read_arm(root: Path, arm: str, csha: str, ids: list, pins: Path | None = None) -> dict:
    """{(mode, k): [(eps, dec_log) of r1, r2]}."""
    data = {}
    for k in SEEDS:
        for r in REPS:
            for mode, pair in check_shard(root / f"{E.name(arm, k)}_r{r}", arm, k, r, csha, ids, pins).items():
                data.setdefault((mode, k), []).append(pair)
    return data


def counts(data: dict, mode: str) -> list:
    return [[strict(eps) for eps, _ in data[mode, k]] for k in SEEDS]


def rates(c: list, n_items: int) -> list:
    return [sum(x) / (n_items * len(x)) for x in c]


def welch_verdict(w: dict) -> str:
    lo, hi = w["ci95"]
    return "有差別（正）" if lo > 0 else "有差別（負）" if hi < 0 else "看不出差別"


def train_share(train_root: Path, arm: str) -> dict:
    """[on, confident, coverage, bootstrap, n] per 100,000-step bin, pooled over the 5 runs (health check passed)."""
    bins = {}
    for k in SEEDS:
        run = train_root / E.name(arm, k)
        assert json.loads((run / "check_s6wg_train.json").read_text())["pass"] is True, f"{run}: health check not passed"
        for line in (run / "logs/train_gate.jsonl").read_text().splitlines():
            row = json.loads(line)
            c = bins.setdefault(str(row["env_steps"] // BIN), [0, 0, 0, 0, 0])
            boot = row["phase"] == "bootstrap"
            for on, cf, cv in zip(row["on"], row["confident"], row["coverage"]):
                c[0], c[1], c[2], c[3], c[4] = c[0] + on, c[1] + cf, c[2] + cv, c[3] + boot, c[4] + 1
    return {"bin_steps": BIN, "fields": ["on", "confident", "coverage", "bootstrap", "n"],
            "bins": dict(sorted(bins.items(), key=lambda kv: int(kv[0])))}


def dev_curve(root: Path, prefix: str) -> dict:
    """{eval_point: [strict count of 120 per model]} from logs/eval.jsonl of <root>/<prefix>_s1..5."""
    out = {}
    for k in SEEDS:
        for line in (root / f"{prefix}_s{k}/logs/eval.jsonl").read_text().splitlines():
            x = json.loads(line)
            out.setdefault(str(x["eval_point"]), []).append(x["per_condition_outcome"].count("strict"))
    return {p: v for p, v in sorted(out.items(), key=lambda kv: int(kv[0])) if len(v) == 5}


def analyze(arm: str, new_root: Path = NEW_ROOT, train_root: Path = TRAIN_ROOT, pins: Path | None = None,
            ref_root: Path = AT.REF_ROOT, ref_pins: Path = AT.REF_PINS, ag_root: Path = AT.NEW_ROOT, ag_pins: Path = AG_PINS,
            dev_ref: dict = DEV_REF) -> dict:
    conds, cpath, csha = SJ.load_conds(False)
    ids = [int(c["id"]) for c in conds]
    n = len(ids)
    data = read_arm(new_root, arm, csha, ids, pins)
    ref = AT.read_group(ref_root, "A", csha, ids, ref_pins=ref_pins)
    ag = AT.read_group(ag_root, "AG", csha, ids, new_pins=ag_pins)
    cells = {}
    for mode in MODES:
        c = counts(data, mode)
        allep = [x for k in SEEDS for eps, _ in data[mode, k] for x in eps]
        cells[mode] = {"counts": c, "model_rate": rates(c, n), "pooled": [sum(map(sum, c)), len(allep)], **AN.failures(allep)}
        if mode != "always_on":
            cells[mode]["gate"] = AGs.gate_stats([p for k in SEEDS for p in data[mode, k]])
    refc = {"A1000h/always_on": counts(ref, "always_on"), "AG1000h/always_on": counts(ag, "always_on"),
            "AG1000h/lcb05": counts(ag, "lcb05")}
    refs = {key: {"counts": c, "model_rate": rates(c, n), "pooled": [sum(map(sum, c)), 2 * n * len(SEEDS)]}
            for key, c in refc.items()}
    on = cells["always_on"]["model_rate"]
    prim = AH.welch(on, refs["A1000h/always_on"]["model_rate"])
    prim["verdict"] = welch_verdict(prim)
    sec = {}
    for key, mode in (("A_native_minus_on", "native"), ("B_lcb05_minus_on", "lcb05")):
        p = AN.paired(cells[mode]["model_rate"], on)
        v, same = AJ.verdict(p)
        sec[key] = {**p, "verdict": v, "same_sign_models": same}
    below = {m: [k for k, x in zip(SEEDS, cells[m]["model_rate"]) if x < 0.05] for m in MODES}
    return {"what": f"S6 joint model with training gate {arm} ({W.ARMS[arm]['teammate_arm']}), analysis; "
                    "descriptive, uncorrected",
            "arm": arm, "when_gate": {k: W.ARMS[arm][k] for k in ("teammate_arm", "rule", "scorer")},
            "conds": {"path": cpath, "sha256": csha, "n": n}, "cells": cells, "references": refs,
            "primary_on_minus_A1000h_on": prim, "secondary": sec,
            "numbers_only": {"on_minus_AG1000h_on": AH.welch(on, refs["AG1000h/always_on"]["model_rate"]),
                             "native_minus_lcb05": AN.paired(cells["native"]["model_rate"], cells["lcb05"]["model_rate"]),
                             "models_below_5pct": below},
            "train_share": train_share(train_root, arm),
            "dev_curves": {"arm": dev_curve(train_root, f"A{arm}1000h"),
                           **{key: dev_curve(root, key) for key, root in dev_ref.items()}}}


def complete_arms(new_root: Path = NEW_ROOT) -> list:
    out = []
    for arm in ARMS:
        if not (ROOT / E.pins_rel(arm)).is_file():
            continue
        st = [new_root / f"{E.name(arm, k)}_r{r}/status.json" for k in SEEDS for r in REPS]
        if all(p.is_file() and json.loads(p.read_text()).get("stopped") == "complete" for p in st):
            out.append(arm)
    return out


_pp, _ci = AT._pp, AT._ci


def _kn(x: list) -> str:
    return f"{x[0]}/{x[1]} ({100 * x[0] / x[1]:.1f}%)" if x[1] else "-"


def minus_l(res: dict, arm: str) -> dict | None:
    """arm - L per mode, Welch on the model rates (numbers only); None unless both arms are in res."""
    if not {arm, "L"} <= set(res):
        return None
    return {m: AH.welch(res[arm]["cells"][m]["model_rate"], res["L"]["cells"][m]["model_rate"]) for m in MODES}


def smoke(arm: str, sdir: Path | None = None, pins: Path | None = None) -> int:
    sdir = sdir or SMOKE_ROOT / f"{E.name(arm, 1)}_r1"
    conds, _, csha = SJ.load_conds(True)
    out = check_shard(sdir, arm, 1, 1, csha, [int(c["id"]) for c in conds], pins, smoke=True)
    parts = [f"{m} {strict(eps)}/{len(eps)} strict, open {'/'.join(map(str, SJ.gate_counts(dl, eps)))}" for m, (eps, dl) in out.items()]
    print(f"analyze_s6wg --arm {arm} --smoke: structure ok; " + "; ".join(parts))
    return 0


def summary_line(a: dict) -> str:
    p, s = a["primary_on_minus_A1000h_on"], a["secondary"]
    return (f"arm {a['arm']}: always on {_kn(a['cells']['always_on']['pooled'])}, primary {_pp(p['diff'])} pp "
            f"{_ci(p['ci95'])} {p['verdict']}; native - on {_pp(s['A_native_minus_on']['mean'])} pp "
            f"{s['A_native_minus_on']['verdict']}; lcb05 - on {_pp(s['B_lcb05_minus_on']['mean'])} pp "
            f"{s['B_lcb05_minus_on']['verdict']}")


def main(argv=None, out_root: Path = OUT_ROOT, smoke_dir: Path | None = None, **kw):
    ap = argparse.ArgumentParser(description="Study 6 when-gate analysis.")
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.smoke:
        if not a.arm:
            ap.error("--smoke needs --arm")
        return smoke(a.arm, smoke_dir, kw.get("pins"))
    out_root.mkdir(parents=True, exist_ok=True)
    if a.arm:
        res = analyze(a.arm, **kw)
        (out_root / f"analysis_s6wg_{a.arm}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        print(f"analyze_s6wg: {summary_line(res)} -> {out_root / f'analysis_s6wg_{a.arm}.json'}")
        return 0
    pins = kw.pop("pins_by_arm", {})
    arms = kw.pop("arms", None) or complete_arms(kw.get("new_root", NEW_ROOT))
    if not arms:
        print("analyze_s6wg: no complete arm")
        return 1
    res = {arm: analyze(arm, pins=pins.get(arm), **kw) for arm in arms}
    btw = {"missing_arms": [x for x in ARMS if x not in res], "F_minus_L": minus_l(res, "F"), "M_minus_L": minus_l(res, "M")}
    (out_root / "analysis_s6wg_all.json").write_text(json.dumps({**res, "between": btw}, indent=1, ensure_ascii=False) + "\n")
    print("analyze_s6wg: " + "; ".join(summary_line(x) for x in res.values()) + f"; not included: {btw['missing_arms'] or 'none'}"
          + f" -> {out_root / 'analysis_s6wg_all.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
