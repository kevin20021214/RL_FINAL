"""Study 6 far-cup training on 10 cm walls, amendment 3 (AMENDMENT_3_smoke_seed_20261218.md): CPU tests (no GPU, no Isaac).
  a. eval_s6rq_tm: --smoke-seed 3 lets eval_s6rq.run / main take the smoke shard of model 3 (stubbed frozen call, out dir
     eval_smoke/<model>_s3_r1, env seed 3) and refuses model 1 / 4 or repeat 2 for the smoke; default 1 = the frozen checks
     (model 1 smoke ok, model 3 smoke refused); real shards unchanged; the smoke structure check reads base_r1 + the seed-3
     model shards of a synthetic smoke folder with pins of s3-5 only (frozen analyze_s6rq.smoke unchanged).
  b. run_s6rq_eval_tm.sh (fed on stdin): bash -n; dry runs with pins s3-5 (S6RQ_DRY_PINS): --group Aq --smoke --smoke-seed 3,
     --group Aq --seeds 3,4,5 --smoke-seed 3 refused while the s3 smoke shard is missing, then 6 shards; default smoke seed 1
     (smoke of s1 refused as not pinned, real eval needs the s1 smoke shard); base unchanged; bad arguments refused; the
     rest of the text == run_s6rq_eval_one.sh.
  c. every file of this folder that existed before is unchanged (sha256), git diff HEAD empty, only new files untracked,
     nothing written under runs/study6/rlood_cup_h10.
Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/rlood_cup_h10/test_s6rq_amend3.py > results/study6/rlood_cup_h10/test_s6rq_amend3_output.txt 2>&1
"""
import contextlib
import hashlib
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NEW = {"AMENDMENT_3_smoke_seed_20261218.md", "eval_s6rq_tm.py", "run_s6rq_eval_tm.sh", "test_s6rq_amend3.py",
       "test_s6rq_amend3_output.txt"}
OLD_FILES = sorted(p for p in HERE.rglob("*") if p.is_file() and p.name not in NEW and "__pycache__" not in p.parts)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


BEFORE = {p: sha(p) for p in OLD_FILES}
RUNS = ROOT / "runs/study6/rlood_cup_h10"
RUNS_BEFORE = sorted(str(p) for p in RUNS.glob("*"))

sys.path.insert(0, str(HERE))
import test_s6rq_amend1 as T1  # noqa: E402  (test_s6rq helpers, partial pins, synthetic shards)
import eval_s6rq_tm as TM  # noqa: E402
import analyze_s6rq as A  # noqa: E402

TS, Q, E, raises = T1.TS, TM.Q, TM.Q.E, T1.raises
TMP = Path("/tmp/claude-1000/s/783649958788/scratchpad/s6rq_amend3_test")
EVAL_TM, EVAL_ONE = "run_" + "s6rq_eval_tm.sh", "run_" + "s6rq_eval_one.sh"  # spelled apart, never on a command line
S345 = [f"{p}_s{k}" for p in ("Aq1000h", "ALq1000h", "AFq1000h") for k in (3, 4, 5)]


def stubbed(fn):
    calls, load_items, sj_run = [], Q.MQ.load_items, Q.WG.sj_run
    Q.MQ.load_items = lambda: (["items"], "results/study6/rlood_cup_h10/conds/x.json", "f" * 64)
    Q.WG.sj_run = lambda: (lambda *a: calls.append((a, dict(Q.SJ.ckpt(a[0])))))
    ckpt0 = dict(Q.EF.CKPT)
    try:
        fn()
    finally:
        Q.MQ.load_items, Q.WG.sj_run = load_items, sj_run
        Q.EF.CKPT.clear()
        Q.EF.CKPT.update(ckpt0)
    return calls


def test_wrapper():
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        t = Path(tmp)
        pins = T1.partial_pins(t, S345)
        TM.patch(3)
        assert Q.run is TM.RUN and Q.main is TM.MAIN and Q.load_pins is T1.EW.load_pins and set(TM.AMEND_CODE) <= set(Q.OWN_CODE)
        calls = stubbed(lambda: (Q.run("Aq", 3, 1, True, "cache/k", pins), Q.run("AFq", 4, 2, False, "cache/k", pins)))
        (a1, c1), (a2, c2) = calls
        assert a1[:3] == (3, "det", 1) and a1[-1] is True and a1[6] == ROOT / "runs/study6/rlood_cup_h10/eval_smoke/Aq1000h_s3_r1"
        assert c1["ckpt_rel"].startswith("runs/study6/rlood_cup_h10/train/Aq1000h_s3/") and E.env_seed("Aq", 3, 1) == 3
        assert a2[:3] == (4, "det", 2) and a2[-1] is False and c2 == E.pin("AFq", 4)
        for bad in (("Aq", 4, 1), ("Aq", 3, 2)):
            assert raises(lambda b=bad: stubbed(lambda: Q.run(*b, True, "cache/k", pins))), bad
        for bad in (["--seed", "4", "--rep", "1"], ["--seed", "3", "--rep", "2"]):
            assert raises(lambda b=bad: Q.main(["--group", "Aq", *b, "--smoke", "--kit", "k"]))
        # default 1: the frozen checks
        TM.patch(1)
        assert raises(lambda: stubbed(lambda: Q.run("Aq", 3, 1, True, "cache/k", pins)))
        (t / "p1").mkdir()
        p1 = T1.partial_pins(t / "p1", ["Aq1000h_s1"])  # own folder: partial_pins writes partial.json
        assert len(stubbed(lambda: Q.run("Aq", 1, 1, True, "cache/k", p1))) == 1
        assert raises(lambda: TM.main(["--smoke-seed", "6", "--analyze-smoke"]))
        # smoke structure check on synthetic seed-3 shards, pins s3-5 only
        TM.patch(3)
        Q.install(pins)
        sconds, _, ssha = TS.J.load_conds(True)
        sm = t / "smoke"
        TS.TR.fake_base_shard(sm / "base_r1", 1, 3, 2, sconds, ssha, smoke=True)
        for g in ("Aq", "ALq", "AFq"):
            TS.model_shard(sm / f"{E.name(g, 3)}_r1", g, 3, 1, {m: (2, 1) for m in E.GROUPS[g]["modes"]}, sconds, ssha, True)
        frozen_smoke = A.smoke
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert TM.smoke_fn()(sm, pins) == 0
        line = out.getvalue()
        assert line.startswith("analyze_s6rq --smoke: structure ok; base 5/16; Aq always_on") and "ALq" in line and "AFq" in line, line
        assert A.smoke is frozen_smoke
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            frozen_smoke(sm, pins)  # frozen: reads only s1 shards -> base only here
        assert "Aq" not in out.getvalue(), out.getvalue()
        # a broken seed-3 shard fails the structure check (wrong env seed)
        import json
        st = json.loads((sm / "Aq1000h_s3_r1/status.json").read_text())
        st["env_seed"] = 1
        (sm / "Aq1000h_s3_r1/status.json").write_text(json.dumps(st))
        assert raises(lambda: TM.smoke_fn()(sm, pins))
        TM.patch(1)
    print("a wrapper ok: --smoke-seed 3: smoke of Aq s3 r1 -> eval_smoke/Aq1000h_s3_r1, env seed 3, pin of s3 (pins s3-5 only); "
          "smoke of s4 or r2 refused (run and CLI); real shard AFq s4 r2 unchanged; default 1 = frozen checks (s3 smoke "
          "refused, s1 smoke ok); smoke structure check reads base_r1 + Aq/ALq/AFq s3 shards (frozen analyze_s6rq.smoke "
          "untouched, reads only s1); a wrong env seed in the s3 shard fails")


def drv(name, *args, env=None):
    with open(HERE / name) as f:
        r = subprocess.run(["bash", "-s", "--", *args], stdin=f, capture_output=True, text=True, cwd=ROOT, env=env)
    return r, [x.split(" ", 2)[2] for x in r.stdout.splitlines()]


def test_driver():
    with open(HERE / EVAL_TM) as f:
        r = subprocess.run(["bash", "-n"], stdin=f, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    tm, one = (HERE / EVAL_TM).read_text(), (HERE / EVAL_ONE).read_text()
    body = lambda s: s[s.index("set -uo pipefail"):]  # noqa: E731
    changed = [x for x in body(tm).splitlines() if x not in body(one).splitlines()]
    assert all("SMOKE_SEED" in x or "AMENDMENT" in x or "usage:" in x or "eval_s6rq_tm.py" in x or "test_s6rq_amend3" in x
               or "SS_SET" in x or "SEEDS[0]" in x or x == '  [ "$GROUP" = base ] && SEEDS=(1)' for x in changed), changed
    for start in ("others() {", "shard_done() {", "nmodes() {", "gpu_run() {"):
        blk = lambda s: s[s.index(start):s.index("\n}\n", s.index(start)) + 3]  # noqa: E731
        assert blk(tm).replace('"$D/eval_s6rq_tm.py" --smoke-seed "$SMOKE_SEED"', '"$D/eval_s6rq_one.py"') == blk(one), start
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        t = Path(tmp)
        env = {**os.environ, "S6RQ_DRY_PINS": str(T1.partial_pins(t, S345))}
        od = t / "od"
        r, lines = drv(EVAL_TM, "--group", "Aq", "--smoke", "--smoke-seed", "3", "--dry-run", str(od), env=env)
        assert r.returncode == 0 and lines[0].startswith("eval_s6rq_one --check-pins: 9 of 15 models pinned") and lines[1:] == [
            "s6rq_eval_smoke_Aq_s3_r1: would run (--group Aq --seed 3 --rep 1 --smoke)",
            "S6RQ eval-one smoke dry run: group Aq, seeds 3, 1 would run, 0 skipped"], lines
        r, lines = drv(EVAL_TM, "--group", "Aq", "--seeds", "3,4,5", "--smoke-seed", "3", "--dry-run", str(od), env=env)
        assert r.returncode == 1 and lines[-1].startswith("the Aq smoke shard") and "Aq1000h_s3_r1" in lines[-1] \
            and "--smoke-seed 3 first" in lines[-1], lines
        T1.done_shard(od / "eval_smoke/Aq1000h_s3_r1", 3)
        r, lines = drv(EVAL_TM, "--group", "Aq", "--seeds", "3,4,5", "--smoke-seed", "3", "--dry-run", str(od), env=env)
        assert r.returncode == 0 and lines[1:] == [f"s6rq_eval_Aq_s{k}_r{r_}: would run (--group Aq --seed {k} --rep {r_})"
                                                    for k in (3, 4, 5) for r_ in (1, 2)] + \
            ["S6RQ eval-one dry run: group Aq, seeds 3 4 5, 6 would run, 0 skipped"], lines
        # default smoke seed 1
        r, lines = drv(EVAL_TM, "--group", "Aq", "--seeds", "3", "--dry-run", str(od), env=env)
        assert r.returncode == 1 and "Aq1000h_s1_r1 is not complete" in lines[-1], lines
        r, lines = drv(EVAL_TM, "--group", "Aq", "--smoke", "--dry-run", str(od), env=env)
        assert r.returncode == 1 and lines[-1].startswith("pins: Aq1000h_s1 not all pinned"), lines
        r, lines = drv(EVAL_TM, "--group", "ALq", "--smoke", "--smoke-seed", "4", "--dry-run", str(od), env=env)
        assert r.returncode == 0 and lines[1] == "s6rq_eval_smoke_ALq_s4_r1: would run (--group ALq --seed 4 --rep 1 --smoke)", lines
        # base unchanged
        r, lines = drv(EVAL_TM, "--group", "base", "--smoke", "--dry-run", str(od), env=env)
        r1, lines1 = drv(EVAL_ONE, "--group", "base", "--smoke", "--dry-run", str(od), env=env)
        assert r.returncode == r1.returncode == 0 and lines == lines1, (lines, lines1)
        for bad in (["--group", "base", "--smoke", "--smoke-seed", "3"], ["--group", "Aq", "--smoke", "--smoke-seed", "6"],
                    ["--group", "Aq", "--smoke", "--smoke-seed"], ["--group", "Aq", "--smoke", "--smoke-seed", "3", "--smoke-seed", "3"],
                    ["--group", "Aq", "--seeds", "2,1"], ["--group", "all"]):
            r, _ = drv(EVAL_TM, *bad, "--dry-run", str(od), env=env)
            assert r.returncode == 1 and "usage: run_s6rq_eval_tm.sh" in r.stdout and r.stdout.strip().endswith("; stop"), (bad, r.stdout)
    print("b driver ok: bash -n; only smoke-seed / file-name lines differ from run_s6rq_eval_one.sh (others, shard_done, "
          "nmodes, gpu_run identical apart from the entry point); dry runs with pins s3-5: Aq smoke seed 3 (1 shard), Aq seeds "
          "3,4,5 refused until eval_smoke/Aq1000h_s3_r1 is complete, then 6 shards; ALq smoke seed 4; default seed 1 (s1 smoke "
          "needed, s1 not pinned refused); base smoke plan == run_s6rq_eval_one.sh; bad arguments refused")


def test_frozen():
    aft = {p: sha(p) for p in OLD_FILES}
    assert aft == BEFORE, [str(p) for p in OLD_FILES if aft[p] != BEFORE[p]]
    st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", str(HERE)], cwd=ROOT, capture_output=True,
                        text=True).stdout.splitlines()
    assert all(x.startswith("?? ") and Path(x[3:]).name in NEW for x in st), st
    assert subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(HERE)], cwd=ROOT).returncode == 0
    assert sorted(str(p) for p in RUNS.glob("*")) == RUNS_BEFORE, "the tests wrote under runs/study6/rlood_cup_h10"
    for f in NEW - {"test_s6rq_amend3_output.txt"}:
        assert not any(w in (HERE / f).read_text() for w in TS.TJ.SEALED_WORDS), f"{f} names a blind set"
    print(f"c frozen ok: {len(OLD_FILES)} existing files of this folder sha256 unchanged, git diff HEAD empty, only the new files "
          "untracked, nothing written under runs/study6/rlood_cup_h10, no blind-set names")


if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True)
    test_wrapper()
    test_driver()
    test_frozen()
    print("ALL OK")
