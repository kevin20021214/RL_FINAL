"""Study 6 far-cup training on 10 cm walls, CPU tests of PART 1 (items and training; no GPU, no Isaac;
DESIGN_rlood_cup_h10_20261218.md). Imports no part-2 file (eval_s6rq, analyze_s6rq, pin_ckpts_s6rq).
Reuses test_s6j's fakes (s6_guard, Isaac stubs) and test_s6rc's helpers (settle_doc, condition_seeds, flat, configs).
  a. items: seed 47004 unused (code lists + a scan of every condition JSON in results/, blind files skipped); candidates twice
     in two scratch dirs (identical, sha256 == the design / items driver value, wall 0.10, reach, overlap 0 vs the open sets,
     the calibration files, the 18 cm fixed-wall items and the s6rc items); freeze on synthetic settle results: counts
     40/40/40/18/17x6, zones 120/120, every wall 0.10; refusals (wall 0.11, short cell, overwrite, used seed).
  b. training: --config_only of Aq / ALq / AFq 1000h_s0..5 vs A1000h / AL1000h / AF1000h _s0..5 key by key (only names, paths,
     the 2 new code hashes, wall_height, cup_x, wall10_train and cup_far_train differ); Aq1000h_s1..5 vs the committed-run
     configs of joint_wall18 A1000w18_s1..5 (same fixed-wall mechanism: only names, paths, code hashes, git / python state,
     wall height 0.10 vs 0.18 and its flag, cup_x, cup_far_train differ); bad names refused; a second patch in one process
     keeps 0.10 / far cups.
  c. health check: the frozen check_s4b3.resets with the 10 cm + far-only patch on synthetic resets (pass; one 11 cm wall,
     one near or one bridge cup fails hard).
  f1. items and training drivers: text checks, committed-file lists hold no part-2 file, bash -n, --dry-run plans and
     refusals (scripts fed on stdin, names spelled apart).
  g. frozen files sha256 unchanged before / after, git clean; no file here names a blind set; nothing written under
     runs/study6/rlood_cup_h10 or conds/; no part-2 module imported.
Usage (repo root):
  cd <repo>/residual && CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
      $PY results/study6/rlood_cup_h10/test_s6rq_part1.py \
      > results/study6/rlood_cup_h10/test_s6rq_part1_output.txt 2>&1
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

J, C, N, M6 = TJ.J, TJ.C, TJ.N, TJ.M6
MI = MQ.MI
raises = TJ.raises
TMP = Path("/tmp/claude-1000/s/783649958788/scratchpad/s6rq10_test")
ITEMS_DRV, TRAIN_DRV = "run_" + "s6rq_items_shared.sh", "run_" + "s6rq_train_shared.sh"  # spelled apart, never on a command line
PART2 = ("pin_ckpts_s6rq.py", "eval_s6rq.py", "run_s6rq_eval_shared.sh", "analyze_s6rq.py", "test_s6rq.py")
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


# ---------------- f. drivers ----------------
def test_drivers_part1():
    pat = r"results/study[3456]/[A-Za-z0-9_]+/(run|chain)_[A-Za-z0-9_]*\.sh"
    txt = {n: (HERE / n).read_text() for n in (ITEMS_DRV, TRAIN_DRV)}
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
            assert (HERE / m).exists() or (ROOT / RC_DIR / m).exists() , (n, m)
        tracked = re.search(r"\nTRACKED=\((.*?)\)\n", x, re.S)[1]
        assert not any(p in tracked for p in PART2), (n, "tracks a part-2 file")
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
    print("f1 drivers ok: items and training drivers: text checks (launcher, offline env on the one launch line, no "
          "CUDA_VISIBLE_DEVICES set, full python path, committed-file refusal, committed-file list without part-2 files, driver "
          "exclusion, smi.log, every named file exists, no stray s6rc names, candidates sha256 pinned); bash -n; dry runs: items "
          "(would run / partial stop, bad args), training (q / Lq / Fq, smoke, seeds, skip, partial stop, bad args)")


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
    assert not any(m in sys.modules for m in ("eval_s6rq", "analyze_s6rq", "pin_ckpts_s6rq")), "a part-2 module was imported"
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
    test_drivers_part1()
    test_frozen()
    print("ALL test_s6rq_part1 OK")
