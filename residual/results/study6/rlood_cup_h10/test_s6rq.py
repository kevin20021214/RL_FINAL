"""Study 6 far-cup training on 10 cm walls, CPU tests (no GPU, no Isaac; DESIGN_rlood_cup_h10_20261218.md).
Reuses test_s6j's fakes (Isaac stubs, real A900_s1 900k SAC on CPU, fake VLA client) and test_s6rc's synthetic shard writers.
  a. items: seed 47004 unused (code lists + a scan of every condition JSON in results/, blind files skipped); candidates twice
     in two scratch dirs (identical, sha256 == the design / items driver value, wall 0.10, reach, overlap 0 vs the open sets,
     the calibration files, the 10 cm fixed-wall items and the s6rc items); freeze on synthetic settle results: counts
     40/40/40/18/17x6, zones 120/120, every wall 0.10; refusals (wall 0.11, short cell, overwrite, used seed).
  b. training: --config_only of Aq / ALq / AFq 1000h_s0..5 vs A1000h / AL1000h / AF1000h _s0..5 key by key (only names, paths,
     the 2 new code hashes, wall_height, cup_x, wall10_train and cup_far_train differ); Aq1000h_s1..5 vs the committed-run
     configs of joint_wall18 A1000w18_s1..5 (same fixed-wall mechanism: only names, paths, code hashes, git state, wall
     height 0.10 vs 0.18 and its flag, cup_x, cup_far_train differ); bad names refused; a second patch in one process keeps
     0.10 / far cups.
  c. health check: the frozen check_s4b3.resets with the 10 cm + far-only patch on synthetic resets (pass; one 11 cm wall,
     one near or one bridge cup fails hard).
  d. evaluation: plan (32 shards), names, out dirs, env seeds, modes, pins shape, CLI refusals; run() up to the frozen call;
     on the real checkpoint: always_on / lcb05 == frozen JointGateM6, res_off == eval_s6ro, native == eval_s6wg arm L (ALq) /
     arm F (AFq) bit for bit; native refused for Aq.
  e. analysis on synthetic shards: every near rule == hand computation with the expected verdict, far / all numbers only,
     training on-share, exit 2 while a shard is missing, AFq native recounted with arm F (an arm-L recount fails), --smoke.
  f. drivers: text checks, bash -n, --dry-run plans and refusals (scripts fed on stdin, names spelled apart).
  g. frozen files sha256 unchanged before / after, git clean; no file here names a blind set; nothing written under
     runs/study6/rlood_cup_h10 or conds/.
Usage (repo root):
  cd <repo>/residual && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
      $PY results/study6/rlood_cup_h10/test_s6rq.py \
      > results/study6/rlood_cup_h10/test_s6rq_output.txt 2>&1
"""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PY = os.environ["PY"]  # python of the lerobot_so101 conda env (README_teammate.md)
RC_DIR = "results/study6/rlood_cup"
FROZEN = [
    f"{RC_DIR}/{f}" for f in ("run_s6rc_train.py", "check_s6rc_train.py", "make_items_s6rc.py", "eval_s6rc.py", "analyze_s6rc.py",
                              "pin_ckpts_s6rc.py", "test_s6rc.py", "DESIGN_rlood_cup_20261217.md", "conds/rlood_cup_n240.json",
                              "conds/rlood_cup_sha256.json")
] + [
    "results/study6/joint_wall18/run_s6w_train.py", "results/study6/joint_wall18/check_s6w_train.py",
    "results/study6/joint_wall18/results/analysis_s6w.json",
    "results/study6/highwall_train/run_s6h_train.py", "results/study6/train_a900/run_s6a_train.py",
    "results/study6/train_a900/check_s6a_train.py", "results/study6/joint_whengate/run_s6wg_train.py",
    "results/study6/joint_whengate/check_s6wg_train.py", "results/study6/joint_whengate/eval_s6wg.py",
    "results/study6/joint_whengate/analyze_s6wg.py", "results/study6/joint_resoff/eval_s6ro.py",
    "results/study6/joint_gate/eval_s6j.py", "results/study6/joint_gate/analyze_s6j.py",
    "results/study6/highwall_eval/pin_ckpts_s6h.py", "results/study6/fixed_wall/make_test_s6f.py",
    "results/study6/fixed_wall/conds/fixwall_test_h180_n240.json", "results/study6/conds/conds_s6.py",
    "results/study4/gate1b_v3/freeze_s4b3.py", "results/study4/gate1b_v3/f5b_env.py", "results/study4/gate1b_v3/check_s4b3.py",
    "results/study4/conds/f5b_dev_n120.json", "results/study6/common/run_gpu_s6_shared.py",
]


def sha(p):
    return hashlib.sha256(Path(ROOT, p).read_bytes()).hexdigest()


BEFORE = {f: sha(f) for f in FROZEN}
OUT_BEFORE = {p: (ROOT / p).exists() for p in ("runs/study6/rlood_cup_h10", "results/study6/rlood_cup_h10/conds")}

sys.path.insert(0, str(ROOT / "results/study6/joint_gate"))
import test_s6j as TJ  # noqa: E402  (installs s6_guard, the Isaac stubs and the features_v1 float32 patch)

import io  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(ROOT / RC_DIR))
sys.path.insert(0, str(HERE))
import test_s6rc as TR  # noqa: E402  (its module level only hashes files and imports the s6rc modules)
import make_items_s6rq as MQ  # noqa: E402
import run_s6rq_train as R  # noqa: E402
import check_s6rq_train as CR  # noqa: E402
import eval_s6rq as EQ  # noqa: E402
import analyze_s6rq as AQ  # noqa: E402

J, C, N, M6 = TJ.J, TJ.C, TJ.N, TJ.M6
MI, E, AR = MQ.MI, EQ.E, AQ.AR
raises = TJ.raises
TMP = Path("/tmp/claude-1000/s/783649958788/scratchpad/s6rq10_test")
ITEMS_DRV, TRAIN_DRV, EVAL_DRV = ("run_" + "s6rq_items_shared.sh", "run_" + "s6rq_train_shared.sh",
                                  "run_" + "s6rq_eval_shared.sh")  # spelled apart, never on a command line
CANDS_SHA = "63e07088e9a864ca1758e90a02179fdceba1cee724a570aacee8594a361e9ce2"
F = MI.C.imports()[0]


# ---------------- a. items ----------------
def frozen_items(t: Path, bad=()):
    cd, sd, od = t / "cands", t / "settle", t / "conds"
    if not (cd / f"{MQ.SET}_cands_summary.json").exists():
        MQ.candidates(cd)
    sd.mkdir(parents=True)
    cp = cd / f"f5b_{MQ.SET}_candidates.json"
    (sd / f"f5b_{MQ.SET}.json").write_text(json.dumps(TR.settle_doc(cp, bad)))
    (sd / f"f5b_{MQ.SET}_check.json").write_text(json.dumps({"pass": True}))
    return MQ.freeze(cd, sd, od), od, cd, sd


def test_items():
    seeds = TR.condition_seeds()
    assert MQ.SEED not in seeds and 47003 in seeds, sorted(s for s in seeds if isinstance(s, int) and s >= 47000)
    MQ.bind()
    assert MI.SET == MQ.SET and MQ.SEED not in MI.used_seeds() and {45002, 47001, 47002, 47003} <= MI.used_seeds()
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        t = Path(tmp)
        summ = MQ.candidates(t / "cands")
        MQ.candidates(t / "cands2")
        cp = t / "cands" / f"f5b_{MQ.SET}_candidates.json"
        assert MI.C.sha(cp) == MI.C.sha(t / "cands2" / cp.name) == CANDS_SHA
        r1, r2 = (json.loads((t / x / "f5b_rlood_h10_reach.json").read_text()) for x in ("cands", "cands2"))
        assert r1.pop("candidates") != r2.pop("candidates") and r1 == r2  # identical but for the absolute candidates path
        d = json.loads(cp.read_text())
        assert d["seed"] == 47004 and d["n"] == 600 and d["ranges"]["wall_height"] == [0.10, 0.10]
        assert all(c["wall_height"] == 0.10 for c in d["conditions"])
        assert F.RANGES["wall_height"] != [0.10, 0.10], "fixed(100) leaked out of its context"
        assert all(summ["reach_cells"][str(i)]["workspace_ok"] == 60 for i in range(10))
        assert summ["overlap"]["zero_exact"] and summ["overlap"]["zero_near_full"]
        assert {"fixwall_test_h180_n240", "rlood_cup_n240", "f5b_dev_n120", "calib_dev_h180"} <= set(summ["old_sha256"])
        assert raises(lambda: MQ.candidates(t / "cands"))  # never overwritten
        fs, od, _, _ = frozen_items(t, bad=(0, 10, 3, 253))
        conds, rel, h = MQ.load_items(od)
        assert h == fs["output"][MQ.OUT] and rel.endswith("conds/rlood_h10_n240.json")
        assert [sum(c["cell"] == i for c in conds) for i in range(10)] == [40, 40, 40, 18, 17, 17, 17, 17, 17, 17]
        assert fs["zones"] == {"inner": 120, "outer": 120} and fs["wall_height_minmax"] == [0.10, 0.10]
        assert raises(lambda: MQ.freeze(t / "cands", t / "settle", od))  # outputs exist
        bad = [dict(c) for c in conds]
        bad[0]["wall_height"] = 0.11
        with MQ.MT.fixed(100):
            assert raises(lambda: MI.check_items(bad, 47004)) and raises(lambda: MI.check_items(conds, 47003))
        sd2, od2 = t / "settle2", t / "conds2"
        sd2.mkdir()
        (sd2 / f"f5b_{MQ.SET}.json").write_text(json.dumps(TR.settle_doc(cp, bad=tuple(range(9, 600, 10))[:21])))
        (sd2 / f"f5b_{MQ.SET}_check.json").write_text(json.dumps({"pass": True}))
        assert raises(lambda: MQ.freeze(t / "cands", sd2, od2), ValueError) and not od2.exists()
    print(f"a items ok: seed 47004 unused ({len(seeds)} seeds over the condition JSONs of results/; 47003 = s6rc); candidates "
          f"twice, identical, sha256 {CANDS_SHA[:12]}.. (600, wall 0.10 only, workspace 600/600, overlap 0 vs "
          f"{len(summ['old_sha256'])} sets incl. fixwall_test_h180 and rlood_cup); freeze 40/40/40/18/17x6, zones 120/120, "
          "wall 0.10; refusals (overwrite, 11 cm wall, wrong seed, short cell)")


# ---------------- b. training config ----------------
PATH_KEYS = TR.PATH_KEYS
PRE = ("import sys, json; sys.path[:0] = ['results/study6/common', 'results/study6/highwall_train', "
       "'results/study6/joint_whengate', 'results/study6/rlood_cup', 'results/study6/rlood_cup_h10']\n"
       "import s6_guard; s6_guard.install()\n")


def test_config_parity():
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        jobs = {}
        refs = {"A1000h": "runs/study6/highwall_train", "AL1000h": "runs/study6/joint_whengate/train",
                "AF1000h": "runs/study6/joint_whengate/train"}
        news = {"Aq1000h": "A1000h", "ALq1000h": "AL1000h", "AFq1000h": "AF1000h"}
        for k in range(6):
            sm = ["--smoke", "--total", "10240"] if k == 0 else []
            for nm in (*refs, *news):
                root = refs.get(nm, "runs/study6/rlood_cup_h10/train")
                r = (root.replace("highwall_train", "highwall_train_smoke") if nm == "A1000h" else root.replace("/train", "/train_smoke")) \
                    if k == 0 else root
                jobs.setdefault(nm, []).append(["--name", f"{nm}_s{k}", "--run_dir", f"{r}/{nm}_s{k}", "--kit", f"cache/kit_x_{k}",
                                                *sm, "--config_only", f"{tmp}/{nm}_{k}.yaml"])
        TR.configs(PRE + "import run_s6h_train as H\nfor a in json.loads(sys.argv[1]): H.patch_a1000().main(a)", jobs["A1000h"])
        for nm, arm in (("AL1000h", "L"), ("AF1000h", "F")):
            TR.configs(PRE + f"import run_s6wg_train as W\nfor a in json.loads(sys.argv[1]): W.patch('--smoke' in a, '{arm}').main(a)",
                       jobs[nm])
        # all three new arms in ONE process, Aq again last: repeated patches keep 0.10 and far cups
        allnew = jobs["Aq1000h"] + jobs["ALq1000h"] + jobs["AFq1000h"]
        TR.configs(PRE + "import run_s6rq_train as R\nfor a in json.loads(sys.argv[1]): R.patch('--smoke' in a, a[1]).main(a)",
                   jobs["Aq1000h"])
        TR.configs(PRE + "import run_s6rq_train as R\nfor a in json.loads(sys.argv[1]): R.patch('--smoke' in a, a[1]).main(a)",
                   jobs["ALq1000h"] + jobs["AFq1000h"])
        assert len(allnew) == 18
        seen = set()
        for new, ref in news.items():
            for k in range(6):
                a, b = (yaml.safe_load(Path(tmp, f"{x}_{k}.yaml").read_text()) for x in (new, ref))
                tc = a["training_conditions"]["f5b"]
                assert a["name"] == f"{new}_s{k}" and a["seed"] == a["env_seed"] == k and a["total"] == (10240 if k == 0 else 1000000)
                assert tc["wall_height"] == [0.10, 0.10] and tc["cup_x"] == [0.91, 1.05], tc
                assert b["training_conditions"]["f5b"]["cup_x"] == [0.83, 1.05]
                assert a["wall10_train"] is True and a["highwall_train"] is True and a["cup_far_train"] == R.CUP_FAR_CFG
                assert a["eval_conditions"] == b["eval_conditions"]
                fa, fb = TR.flat(a), TR.flat(b)
                for key in dict.fromkeys([*fa, *fb]):
                    va, vb = fa.get(key, "<absent>"), fb.get(key, "<absent>")
                    if va == vb:
                        continue
                    ok = (key in PATH_KEYS or key in ("training_conditions.f5b.cup_x", "training_conditions.f5b.wall_height", "wall10_train")
                          or key.startswith("cup_far_train.") or (key.startswith("code_sha256.") and vb == "<absent>" and key[12:] in R.CODE))
                    assert ok, (new, k, key, va, vb)
                    seen.add(key.split(".")[0] if key.startswith(("code_sha256.", "cup_far_train.")) else key)
                assert set(a["code_sha256"]) - set(b["code_sha256"]) == set(R.CODE)
                if new == "Aq1000h":
                    assert "when_gate" not in a
                else:
                    assert a["when_gate"] == b["when_gate"] and a["when_gate"]["arm"] == new[1]
        # Aq vs the configs the committed joint_wall18 runs wrote (A1000w18_s1..5): same mechanism, 0.18 there
        seen18 = set()
        for k in range(1, 6):
            a = yaml.safe_load(Path(tmp, f"Aq1000h_{k}.yaml").read_text())
            b = yaml.safe_load((ROOT / f"runs/study6/joint_wall18/train/A1000w18_s{k}/config.yaml").read_text())
            assert b["wall18_train"] is True and b["training_conditions"]["f5b"]["wall_height"] == [0.18, 0.18]
            fa, fb = TR.flat(a), TR.flat(b)
            for key in dict.fromkeys([*fa, *fb]):
                va, vb = fa.get(key, "<absent>"), fb.get(key, "<absent>")
                if va == vb:
                    continue
                ok = (key in PATH_KEYS or key in ("head", "python", "sys_executable") or key.startswith(("code_sha256.", "cup_far_train."))
                      or key in ("training_conditions.f5b.cup_x", "training_conditions.f5b.wall_height", "wall10_train", "wall18_train"))
                assert ok, (k, key, va, vb)
                seen18.add(key.split(".")[0] if key.startswith(("code_sha256.", "cup_far_train.")) else key)
        r = subprocess.run([PY, "-c", PRE + "import run_s6rq_train as R\nS = R.patch(False, 'AFq1000h_s1')\nimport f5b_env\n"
                            "assert f5b_env.F5B['wall_height'] == (0.10, 0.10) and f5b_env.F5B['cup_x'] == (0.91, 1.05)\n"
                            "for bad in ('AF1000h_s1', 'Aq1000h_s1', 'ALq1000h_s6', 'AXq1000h_s1', 'Ao1000h_s1'):\n"
                            "    try:\n        R.arm_of(bad) if bad[1] in 'Xo' else S.parse(bad)\n    except ValueError:\n        pass\n"
                            "    else:\n        raise SystemExit(bad)\n"
                            "try:\n    R.patch(False, 'Aq1000h_s1')\nexcept AssertionError:\n    print('refused')\n"],
                           cwd=ROOT, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        assert r.returncode == 0 and r.stdout.strip().endswith("refused"), r.stdout + r.stderr
    print(f"b config parity ok: Aq / ALq / AFq 1000h_s0..5 vs A1000h / AL1000h / AF1000h _s0..5 key by key (all new configs "
          f"from 2 processes with repeated patches); differing keys {sorted(seen)}; when_gate of ALq / AFq == AL1000h / AF1000h; "
          f"Aq1000h_s1..5 vs the joint_wall18 A1000w18_s1..5 run configs: differing keys {sorted(seen18)} (same "
          "fixed-wall mechanism, 18 cm there); bad names refused; an Aq patch after a gated patch refused")


# ---------------- c. health check ----------------
def reset_rows(xs, h=0.10, seed=0):
    g = np.random.default_rng(seed)
    out = []
    for x in xs:
        wy, cl = g.uniform(-0.215, -0.165), g.uniform(0.05, 0.14)
        out.append({"initial_condition": {"cup_pos": [float(x), float(wy + cl), 0.8], "wall_pos": [0.0, float(wy), float(h + 0.64)]}})
    return out


def test_health():
    CK = CR.check_module(False, "Aq1000h_s1")
    g = np.random.default_rng(1)
    far = reset_rows(g.uniform(0.91, 1.05, 400))
    ok = CK.C3.resets(far)
    assert ok["ok"] and not ok["hard"] and ok["inner"] == ok["bridge"] == 0 and ok["ks_checked"], ok
    for extra, what in ((reset_rows([0.95], h=0.11), "11 cm wall"), (reset_rows([0.85]), "near"), (reset_rows([0.90]), "bridge")):
        r = CK.C3.resets(far + extra)
        assert r["hard"] and not r["ok"] and r["out_of_range"] == 1, what
    assert R.arm_of("ALq1000h_s3") == "L" and R.arm_of("AFq1000h_s3") == "F" and R.arm_of("Aq1000h_s3") == ""
    print(f"c health ok: frozen check_s4b3.resets with wall (0.10, 0.10), cup_x (0.91, 1.05), bridge share 0: 400 far resets at "
          f"10 cm pass (KS {ok['cup_x_ks']:.3f} < {ok['ks_limit']:.3f}); one 11 cm wall, one near or one bridge reset fails hard")


# ---------------- d. evaluation ----------------
def fake_pins(t: Path) -> Path:
    EQ.install()  # adds the new groups to eval_s6rc.GROUPS (E.name needs them)
    d = {"ckpts": {E.name(g, k): [{"tag": "p1000k", "nominal_step": 1000000, "env_steps": 1000192,
                                   "ckpt_rel": f"runs/study6/rlood_cup_h10/train/{E.name(g, k)}/ckpt/step_01000192.pt",
                                   "ckpt_sha256": f"{g}{k}".ljust(64, "0")}] for g in EQ.NEW_GROUPS for k in EQ.SEEDS}}
    p = t / "pins_s6rq.json"
    p.write_text(json.dumps(d))
    return p


def test_eval_job():
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        t = Path(tmp)
        pins = fake_pins(t)
        EQ.install(pins)
        pl = EQ.plan()
        assert len(pl) == 32 and pl[:2] == [("base", 1, 1), ("base", 1, 2)] and pl[2] == ("Aq", 1, 1) and pl[-1] == ("AFq", 5, 2)
        assert [g for g, _, _ in pl[2::10]] == ["Aq", "ALq", "AFq"]
        assert EQ.out_dir("AFq", 3, 2, False) == ROOT / "runs/study6/rlood_cup_h10/eval/AFq1000h_s3_r2"
        assert EQ.out_dir("base", 1, 1, True) == ROOT / "runs/study6/rlood_cup_h10/eval_smoke/base_r1"
        assert [E.env_seed("AFq", 3, r) for r in (1, 2)] == [3, 103] and [E.env_seed("base", 1, r) for r in (1, 2)] == [1, 101]
        assert E.GROUPS["Aq"]["modes"] == ("always_on", "res_off", "lcb05") and E.GROUPS["AFq"]["modes"][-1] == "native"
        assert E.pin("ALq", 4)["ckpt_rel"] == "runs/study6/rlood_cup_h10/train/ALq1000h_s4/ckpt/step_01000192.pt"
        assert E.pin("A", 2)["ckpt_rel"] == "runs/study6/highwall_train/A1000h_s2/ckpt/step_01000192.pt"  # frozen pin kept
        assert all(Path(ROOT, f).is_file() for f in EQ.OWN_CODE)
        bad = json.loads(pins.read_text())
        del bad["ckpts"]["AFq1000h_s1"]
        Path(t, "bad.json").write_text(json.dumps(bad))
        assert raises(lambda: EQ.load_pins(Path(t, "bad.json")))
        for b in (["--group", "base", "--seed", "2", "--rep", "1"], ["--group", "AFq", "--seed", "2", "--rep", "1", "--smoke"],
                  ["--group", "A", "--seed", "1", "--rep", "1"], ["--group", "Aq", "--seed", "6", "--rep", "1"]):
            assert raises(lambda b=b: EQ.main([*b, "--kit", "k"])), b
        calls, load_items, sj_run, part6a = [], EQ.MQ.load_items, EQ.WG.sj_run, EQ.T.run_part6a
        EQ.MQ.load_items = lambda: (["items"], "results/study6/rlood_cup_h10/conds/x.json", "f" * 64)
        EQ.WG.sj_run = lambda: (lambda *a: calls.append(("sj", a, EQ.SJ.MODES, EQ.SJ.gate_cls, dict(EQ.SJ.ckpt(a[0])))))
        EQ.T.run_part6a = lambda *a: calls.append(("6a", a))
        ckpt0 = dict(EQ.EF.CKPT)
        try:
            EQ.run("AFq", 2, 1, False, "cache/k", pins)
            EQ.run("Aq", 3, 2, False, "cache/k", pins)
            EQ.run("base", 1, 2, False, "cache/k", pins)
            EQ.run("ALq", 1, 1, True, "cache/k", pins)
        finally:
            EQ.MQ.load_items, EQ.WG.sj_run, EQ.T.run_part6a = load_items, sj_run, part6a
            EQ.EF.CKPT.clear()
            EQ.EF.CKPT.update(ckpt0)
        (_, a1, m1, _, c1), (_, a2, m2, _, c2) = calls[0], calls[1]
        assert a1[:3] == (2, "det", 1) and a1[6] == EQ.out_dir("AFq", 2, 1, False) and m1 == EQ.MODES4 and c1 == E.pin("AFq", 2)
        assert a2[:3] == (3, "det", 2) and m2 == E.MODES3 and c2 == E.pin("Aq", 3)
        assert calls[2][0] == "6a" and calls[2][1][0] == E.base_job(2) and calls[2][1][4] == EQ.out_dir("base", 1, 2, False)
        assert calls[3][1][3] == J.load_conds(True)[0] and calls[3][1][-1] is True
        assert set(EQ.OWN_CODE) <= set(EQ.T.CODE_TO_HASH)
    print("d1 eval job ok: plan 32 shards (base r1-2, then Aq, ALq, AFq x 5 models x 2 repeats), out dirs, env seeds (r1 = k, "
          "r2 = 100 + k; base 1 / 101), modes, pins (new shape, frozen pins kept for other groups), CLI refusals; run() hands the "
          "frozen eval_s6j.run the pin, modes and class, run_part6a the base job; smoke = 16 calibration items")


def test_modes_real():
    sac = TJ.real_sac()
    ck = J.ckpt(1)
    st = torch.load(io.BytesIO((ROOT / ck["ckpt_rel"]).read_bytes()), map_location="cpu", weights_only=False)
    frozen = E.FROZEN_GATE_CLS(M6, C)
    ref = {}
    for nm, cls, mode in (("on", frozen, "always_on"), ("lcb05", frozen, "lcb05"), ("res_off", E.RO.gate_cls(M6, C), "res_off"),
                          ("native_L", E.WG.gate_cls_for("L")(M6, C), "native"), ("native_F", E.WG.gate_cls_for("F")(M6, C), "native")):
        x = TJ.make_runner(cls, sac, "det", mode)
        ref[nm] = (x, *TJ.act(x)[1:])
    lines = []
    for g, arm in EQ.NATIVE_ARM.items():
        cls = EQ.gate_cls_for(arm)(M6, C)
        assert E.RO.FROZEN_GATE_CLS is E.FROZEN_GATE_CLS
        for mode in E.GROUPS[g]["modes"]:
            nm = {"always_on": "on", "native": f"native_{arm}"}.get(mode, mode)
            x = TJ.make_runner(cls, sac, "det", mode)
            _, a, ex = TJ.act(x)
            fx, fa, fex = ref[nm]
            assert torch.equal(a, fa) and torch.equal(ex, fex) and x.dec_log == fx.dec_log, (g, mode)
            if mode == "native":
                assert x.target_loaded == ck and all(torch.equal(p, st["target"][n]) for n, p in sac.target.state_dict().items())
                AR.AW.check_native(x.dec_log, arm, g)
                lines.append(f"{g} native {sum(x.dec_log[-1]['on'])}/{N} on")
        if arm is None:
            assert raises(lambda cls=cls: TJ.act(TJ.make_runner(cls, sac, "det", "native")))
    print(f"d2 modes on the real A900_s1 checkpoint ok: Aq / ALq / AFq classes: always_on and lcb05 == frozen JointGateM6, "
          f"res_off == eval_s6ro, native == eval_s6wg arm L (ALq) / arm F (AFq), target critic from the checkpoint "
          f"({', '.join(lines)}) bit for bit; native refused for Aq")


# ---------------- e. analysis ----------------
NEAR = {  # (r1, r2) near strict counts of 120 per model; far = near // 2 + 10
    ("Aq", "always_on"): [(60, 62), (50, 52), (70, 68), (55, 57), (65, 63)],
    ("Aq", "res_off"): [(10, 9), (11, 8), (9, 10), (10, 10), (8, 11)],
    ("Aq", "lcb05"): [(61, 62), (49, 52), (72, 68), (53, 57), (65, 63)],
    ("ALq", "always_on"): [(80, 82), (85, 83), (78, 80), (90, 88), (84, 86)],
    ("ALq", "res_off"): [(10, 10)] * 5,
    ("ALq", "lcb05"): [(81, 82), (84, 83), (80, 80), (88, 88), (84, 87)],
    ("ALq", "native"): [(90, 92), (97, 95), (87, 89), (101, 99), (97, 99)],
    ("AFq", "always_on"): [(62, 60), (52, 50), (68, 70), (57, 55), (63, 65)],
    ("AFq", "res_off"): [(9, 9)] * 5,
    ("AFq", "lcb05"): [(62, 61), (51, 50), (69, 70), (56, 55), (64, 65)],
    ("AFq", "native"): [(50, 52), (40, 42), (60, 58), (45, 47), (55, 53)],
}
BASE = (10, 8)
WANT = {"1a_Aq": "有差別（正）", "1b_Aq": "有效果（正）", "2b_Aq": "看不出效果",
        "1a_ALq": "有差別（正）", "1b_ALq": "有效果（正）", "2a_ALq": "有效果（正）", "2b_ALq": "看不出效果",
        "1a_AFq": "有差別（正）", "1b_AFq": "有效果（正）", "2a_AFq": "有效果（負）", "2b_AFq": "看不出效果",
        "3a_ALq_minus_Aq": "有差別（正）", "3b_AFq_minus_Aq": "看不出差別"}


def dec_rows(mode: str, nb: int, arm: str) -> list:
    out = []
    for bi in range(nb):
        for m in range(40):
            row = {"batch": bi, "m": m, "mode": mode, "stage": [m % 5] * N, "logp": None}
            if mode in ("lcb05", "native"):
                am = [0.01 if (m + j) % 2 else -0.01 for j in range(N)]
                sd = [0.03 if j % 3 else 0.01 for j in range(N)]
                on = R.W.confident(arm, am, sd).tolist() if mode == "native" else [a - 0.5 * s > 0 for a, s in zip(am, sd)]
                row.update(a_mean=am, a_std=sd, on=on)
                if mode == "native":
                    row["scorer"] = "target"
            else:
                row["on"] = [True] * N
            out.append(row)
    return out


def model_shard(sdir, g, k, r, counts_by_mode, conds, csha, smoke=False, arm=None):
    st = {"model": f"A900_s{k}", "block": "det", "rep": r, "env_seed": E.env_seed(g, k, r), "stopped": "complete",
          "termination_mismatch": 0, "conds": {"sha256": csha}, "enable_enhanced_determinism": False, "smoke": smoke,
          "checkpoint": E.pin(g, k), "modes": []}
    for mode, (nn, nf) in counts_by_mode.items():
        eps = TR.episodes(conds, nn, nf)
        dec = dec_rows(mode, (len(conds) + N - 1) // N, arm or EQ.NATIVE_ARM[g] or "L")
        files = TR.write_mode(sdir, mode, 1000192, eps, dec)
        on_k, dec_n = J.gate_counts(dec, eps)
        st["modes"].append({"mode_dir": mode, "termination_mismatch": 0, "on_k": on_k, "dec_n": dec_n, "files": files})
    (sdir / "status.json").write_text(json.dumps(st))


def counts(g, k, r):
    return {m: (v[k - 1][r - 1], v[k - 1][r - 1] // 2 + 10) for (gg, m), v in NEAR.items() if gg == g}


def fake_world(t: Path, conds, csha, skip=()):
    root = t / "eval"
    for r, nn in zip(EQ.REPS, BASE):
        TR.fake_base_shard(root / f"base_r{r}", r, nn, nn // 2 + 10, conds, csha)
    for g in AQ.GROUPS:
        for k in EQ.SEEDS:
            for r in EQ.REPS:
                if (g, k, r) not in skip:
                    model_shard(root / f"{E.name(g, k)}_r{r}", g, k, r, counts(g, k, r), conds, csha)
    tr = t / "train"
    for g in ("ALq", "AFq"):
        for k in EQ.SEEDS:
            (tr / E.name(g, k) / "logs").mkdir(parents=True)
            rows = [{"phase": "bootstrap", "on": [True] * N}] + [{"phase": "gate", "on": [j < k + (g == "AFq") for j in range(N)]}] * 3
            (tr / E.name(g, k) / "logs/train_gate.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    return root, tr


def test_analysis():
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        t = Path(tmp)
        _, od, _, _ = frozen_items(t / "items")
        conds, cpath, csha = MQ.load_items(od)
        load_items = AQ.MQ.load_items
        AQ.MQ.load_items = lambda: (conds, cpath, csha)
        try:
            pins = fake_pins(t)
            EQ.install(pins)
            root, tr = fake_world(t, conds, csha, skip={("AFq", 5, 2)})
            kw = {"root": root, "train_root": tr, "pins": pins}
            assert AQ.main([], out_root=t / "out", **kw) == 2 and not (t / "out").exists()
            assert AQ.missing(root) == ["AFq1000h_s5_r2"]
            model_shard(root / "AFq1000h_s5_r2", "AFq", 5, 2, counts("AFq", 5, 2), conds, csha)
            assert AQ.main([], out_root=t / "out", **kw) == 0
            a = json.loads((t / "out/analysis_s6rq.json").read_text())
            md = (t / "out/report_s6rq_fragment.md").read_text()
            rate = lambda g, m: [sum(x) / 240 for x in NEAR[g, m]]  # noqa: E731
            base = sum(BASE) / 240
            assert abs(a["base_rate"]["inner"] - base) < 1e-12

            def hand_paired(x, y):
                d = [p - q for p, q in zip(x, y)]
                m, h = np.mean(d), stats.t.ppf(0.975, 4) * np.std(d, ddof=1) / np.sqrt(5)
                return m, m - h, m + h

            want = {}
            for g in AQ.GROUPS:
                on = rate(g, "always_on")
                want[f"1a_{g}"] = hand_paired(on, [base] * 5)
                want[f"1b_{g}"] = hand_paired(on, rate(g, "res_off"))
                if g != "Aq":
                    want[f"2a_{g}"] = hand_paired(rate(g, "native"), on)
                want[f"2b_{g}"] = hand_paired(rate(g, "lcb05"), on)
            want["3a_ALq_minus_Aq"] = TR.hand_welch(rate("ALq", "always_on"), rate("Aq", "always_on"))
            want["3b_AFq_minus_Aq"] = TR.hand_welch(rate("AFq", "always_on"), rate("Aq", "always_on"))
            assert set(a["rules"]["inner"]) == set(want) == set(WANT)
            for key, (m, lo, hi) in want.items():
                p = a["rules"]["inner"][key]
                got = (p.get("mean", p.get("diff")), *p["ci95"])
                assert np.allclose(got, (m, lo, hi), atol=1e-12), (key, got, (m, lo, hi))
                assert p["verdict"] == WANT[key], (key, p["verdict"], WANT[key])
                assert a["rules"]["outer"][key]["verdict"] is None and a["rules"]["all"][key]["verdict"] is None
            far = lambda g, m: [sum(y // 2 + 10 for y in x) / 240 for x in NEAR[g, m]]  # noqa: E731
            assert np.isclose(a["rules"]["outer"]["1b_AFq"]["mean"], np.mean(far("AFq", "always_on")) - np.mean(far("AFq", "res_off")))
            s = a["cells"]["ALq/native"]["inner"]
            assert np.allclose(s["rates"], rate("ALq", "native")) and np.isclose(s["sd_population"], np.std(rate("ALq", "native")))
            assert np.isclose(s["sd_sample"], np.std(rate("ALq", "native"), ddof=1))
            assert "AFq/native_minus_always_on" in a["numbers_only"]["all"] and "Aq/native_minus_always_on" not in a["numbers_only"]["all"]
            ts = a["train_on_share"]
            assert ts["Aq"]["share"]["1"] == 1.0 and ts["ALq"]["on_n"]["2"] == [6, 48] and ts["AFq"]["on_n"]["2"] == [9, 48]
            assert a["below_5pct_always_on"] == {"Aq": [], "ALq": [], "AFq": []}
            assert "reference_A1000w18" not in a
            for w in ("有差別（正）", "有效果（負）", "看不出差別", "只列數字", "近杯", "遠杯", "原始 VLA", "10 公分", "弄壞"):
                assert w in md, w
            # AFq native rows are recounted with arm F: rows written with the arm L rule fail
            sd = root / "AFq1000h_s1_r1"
            import shutil
            shutil.rmtree(sd)
            model_shard(sd, "AFq", 1, 1, counts("AFq", 1, 1), conds, csha, arm="L")
            assert raises(lambda: AQ.analyze(**kw))
            shutil.rmtree(sd)
            model_shard(sd, "AFq", 1, 1, counts("AFq", 1, 1), conds, csha)
            AQ.analyze(**kw)
            # --smoke on the 16 calibration items
            sconds, _, ssha = J.load_conds(True)
            sm = t / "smoke"
            TR.fake_base_shard(sm / "base_r1", 1, 3, 2, sconds, ssha, smoke=True)
            for g in AQ.GROUPS:
                model_shard(sm / f"{E.name(g, 1)}_r1", g, 1, 1, {m: (2, 1) for m in E.GROUPS[g]["modes"]}, sconds, ssha, True)
            assert AQ.smoke(sm, pins) == 0
        finally:
            AQ.MQ.load_items = load_items
    print("e analysis ok: synthetic shards (base 2 repeats; Aq 3 modes; ALq, AFq 4 modes) -> every near rule == hand computation "
          "(one-sample t df 4 vs the pooled base, paired t(4), Welch) with the expected verdicts " + "/".join(WANT.values())
          + "; far and all 240 numbers only; per-model sample and population std; training on-share after bootstrap; "
          "exit 2 and nothing written while a shard is missing; "
          "AFq native recounted with arm F (arm-L rows refused); --smoke structure ok")


# ---------------- f. drivers ----------------
def test_drivers():
    pat = r"results/study[3456]/[A-Za-z0-9_]+/(run|chain)_[A-Za-z0-9_]*\.sh"
    txt = {n: (HERE / n).read_text() for n in (ITEMS_DRV, TRAIN_DRV, EVAL_DRV)}
    common = (PY, "results/study6/common/run_gpu_s6_shared.py", "export HF_HUB_OFFLINE=1", "export TRANSFORMERS_OFFLINE=1",
              "unset CUDA_VISIBLE_DEVICES", "git diff --quiet HEAD", "git ls-files --error-unmatch", "NEED_FREE_MIB=14000",
              "DRIVERS='" + pat + "'", 'stop() { say "$*; stop"; exit 1; }', 'pgrep -f "$DRIVERS"',
              "cp -a cache/kit/cache cache/kit/data", "D=results/study6/rlood_cup_h10", "smi.log")
    for n, x in txt.items():
        for s in common:
            assert s in x, (n, s)
        assert not re.search(r"CUDA_VISIBLE_DEVICES=[0-9]", x) and "export CUDA_VISIBLE_DEVICES" not in x
        code = "\n".join(y for y in x.splitlines() if not y.lstrip().startswith("#"))
        for f in ("run_s6rc_train.py", "eval_s6rc.py", "make_items_s6rc.py", "analyze_s6rc.py"):
            code = code.replace(f, "")
        assert "s6rc" not in code, n  # only the frozen modules it tracks, never an s6rc name, ledger or output
        launch = [y for y in x.splitlines() if '"$GPU_LAUNCHER" "$L"' in y]
        assert len(launch) == 1 and launch[0].lstrip().startswith("env -u CUDA_VISIBLE_DEVICES HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1")
        assert re.search(pat, f"results/study6/rlood_cup_h10/{n}")
        for m in re.findall(r'"\$(?:D|RC)/([A-Za-z0-9_.]+)"', x):
            assert (HERE / m).exists() or (ROOT / RC_DIR / m).exists() or m == "CKPT_PINS_s6rq.json", (n, m)  # pins: after training
        with open(HERE / n) as f:
            r = subprocess.run(["bash", "-n"], stdin=f, capture_output=True, text=True)
        assert r.returncode == 0, (n, r.stderr)
    assert f"CANDS_SHA={CANDS_SHA}" in txt[ITEMS_DRV]
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        od = Path(tmp, "od")
        r, lines = drv(ITEMS_DRV, "--dry-run", str(od))
        assert r.returncode == 0 and lines[1] == f"s6rq_settle: would run (settle --kit cache/kit_s6rq_settle, output {od}/settle/f5b_rlood_h10.json)", lines
        assert lines[-1] == f"S6RQ items dry run complete; output {od}", lines
        (od / "settle").mkdir(parents=True)
        (od / "settle/f5b_rlood_h10.json").write_text("{}")
        r, lines = drv(ITEMS_DRV, "--dry-run", str(od))
        assert r.returncode == 1 and lines[-1].endswith("(partial hard stop); stop"), lines
        r, _ = drv(ITEMS_DRV, "--x")
        assert r.returncode == 1 and "usage: run_s6rq_items_shared.sh" in r.stdout
        (od / "AFq1000h_s1").mkdir()
        (od / "AFq1000h_s1/status.json").write_text(json.dumps({"stopped": "complete"}))
        (od / "AFq1000h_s1/check_s6rq_train.json").write_text(json.dumps({"pass": True}))
        r, lines = drv(TRAIN_DRV, "--arm", "Fq", "--dry-run", str(od))
        want = ["s6rq_AFq1000h_s1: already passed; skipped"]
        want += [f"s6rq_AFq1000h_s{k}: would run (--name AFq1000h_s{k} --run_dir {od}/AFq1000h_s{k})" for k in range(2, 6)]
        assert r.returncode == 0 and lines == want + ["S6RQ train dry run complete: arm Fq, seeds 1,2,3,4,5, 4 run, 1 skipped"], lines
        for arm, nm in (("q", "Aq1000h"), ("Lq", "ALq1000h")):
            r, lines = drv(TRAIN_DRV, "--arm", arm, "--smoke", "--dry-run", str(od))
            assert lines == [f"s6rq_smoke_{nm}_s0: would run (--name {nm}_s0 --run_dir {od}/{nm}_s0 --smoke --total 10240)",
                             f"S6RQ train smoke dry run complete: arm {arm}, 1 run, 0 skipped; see {od}"], lines
        r, lines = drv(TRAIN_DRV, "--arm", "Lq", "--seeds", "2,4", "--dry-run", str(od))
        assert r.returncode == 0 and lines[-1] == "S6RQ train dry run complete: arm Lq, seeds 2,4, 2 run, 0 skipped", lines
        (od / "ALq1000h_s1").mkdir()
        r, lines = drv(TRAIN_DRV, "--arm", "Lq", "--dry-run", str(od))
        assert r.returncode == 1 and lines[-1].endswith("check_s6rq_train.json; stop"), lines
        for bad in ([], ["--arm", "L"], ["--arm", "o"], ["--arm", "q", "--seeds", "2,1"], ["--arm", "q", "--seeds", "1", "--smoke"]):
            r, _ = drv(TRAIN_DRV, *bad)
            assert r.returncode == 1 and "usage: run_s6rq_train_shared.sh" in r.stdout and r.stdout.strip().endswith("; stop"), bad
        ev = Path(tmp, "ev")
        r, lines = drv(EVAL_DRV, "--group", "all", "--dry-run", str(ev))
        assert r.returncode == 0 and len(lines) == 33 and lines[-1] == "S6RQ eval dry run: groups base Aq ALq AFq, 32 would run, 0 skipped", lines
        assert lines[0] == "s6rq_eval_base_r1: would run (--group base --seed 1 --rep 1)", lines
        assert lines[2] == "s6rq_eval_Aq_s1_r1: would run (--group Aq --seed 1 --rep 1)", lines
        r, lines = drv(EVAL_DRV, "--group", "all", "--smoke", "--dry-run", str(ev))
        assert lines == ["s6rq_eval_smoke_base_r1: would run (--group base --seed 1 --rep 1 --smoke)"] + \
            [f"s6rq_eval_smoke_{g}_s1_r1: would run (--group {g} --seed 1 --rep 1 --smoke)" for g in ("Aq", "ALq", "AFq")] + \
            ["S6RQ eval smoke dry run: groups base Aq ALq AFq, 4 would run, 0 skipped"], lines
        (ev / "ALq1000h_s1_r1").mkdir(parents=True)
        (ev / "ALq1000h_s1_r1/status.json").write_text(json.dumps({"stopped": "complete", "termination_mismatch": 0,
                                                                   "modes": [{"termination_mismatch": 0}] * 4}))
        r, lines = drv(EVAL_DRV, "--group", "ALq", "--dry-run", str(ev))
        assert r.returncode == 0 and lines[0] == "s6rq_eval_ALq_s1_r1: already complete; skipped" and lines[-1].endswith("9 would run, 1 skipped"), lines
        (ev / "Aq1000h_s1_r1").mkdir(parents=True)
        (ev / "Aq1000h_s1_r1/status.json").write_text(json.dumps({"stopped": "complete", "termination_mismatch": 0,
                                                                  "modes": [{"termination_mismatch": 0}] * 4}))
        r, lines = drv(EVAL_DRV, "--group", "Aq", "--dry-run", str(ev))
        assert r.returncode == 1 and lines[-1].endswith("(partial shard hard stop); stop"), lines
        for bad in ([], ["--group", "X"], ["--group", "A"], ["--group", "Aq", "--on-only"], ["--group", "Aq", "--smoke", "--smoke"], ["--dry-run"]):
            r, _ = drv(EVAL_DRV, *bad)
            assert r.returncode == 1 and r.stdout.strip().endswith("; stop"), (bad, r.stdout)
    print("f drivers ok: text checks (launcher, offline env on the one launch line, no CUDA_VISIBLE_DEVICES set, full python path, "
          "committed-file refusal, driver exclusion, smi.log, every named file exists, no stray s6rc names, candidates sha256 "
          "pinned); bash -n; dry runs: items (would run / partial stop), training (q / Lq / Fq, smoke, seeds, skip, partial stop, "
          "bad args), evaluation (all 32, smoke base / Aq / ALq / AFq, skip, mode-count mismatch stop, bad args)")


def drv(name, *args):
    with open(HERE / name) as f:
        r = subprocess.run(["bash", "-s", "--", *args], stdin=f, capture_output=True, text=True, cwd=ROOT)
    return r, [x.split(" ", 2)[2] for x in r.stdout.splitlines()]


# ---------------- g. frozen files + blind words ----------------
def test_frozen():
    aft = {f: sha(f) for f in FROZEN}
    assert aft == BEFORE, [f for f in FROZEN if aft[f] != BEFORE[f]]
    st = subprocess.run(["git", "status", "--porcelain", "--", *FROZEN, RC_DIR, "results/study6/joint_wall18",
                         "results/study6/joint_whengate", "results/study6/joint_whengate_reseed"],
                        cwd=ROOT, capture_output=True, text=True).stdout
    assert st == "", st
    for f in sorted(HERE.glob("*")):
        if f.is_file() and not f.name.endswith("_output.txt"):
            assert not any(w in f.read_text() for w in TJ.SEALED_WORDS), f"{f.name} names a blind set"
    for s in TJ.SEALED:
        assert raises(lambda s=s: TJ.s6_guard.check(ROOT / s), PermissionError), s
    assert {p: (ROOT / p).exists() for p in OUT_BEFORE} == OUT_BEFORE, "the tests wrote under runs/study6/rlood_cup_h10 or conds/"
    print(f"g frozen ok: {len(FROZEN)} frozen files sha256 unchanged before / after, git clean (incl. rlood_cup, joint_wall18, "
          "joint_whengate, joint_whengate_reseed); no file here names a blind set; s6_guard blocks the blind sets; nothing "
          "written under runs/study6/rlood_cup_h10 or conds/")


if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True)
    print(f"numpy {np.__version__}, torch {torch.__version__}")
    test_items()
    test_config_parity()
    test_health()
    test_eval_job()
    test_modes_real()
    test_analysis()
    test_drivers()
    test_frozen()
    print("ALL test_s6rq OK")
