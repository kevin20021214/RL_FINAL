"""Study 6 far-cup training on 10 cm walls, amendment 1 (AMENDMENT_1_order_20261218.md): CPU tests (no GPU, no Isaac).
  a. pin_one_s6rq on fake run folders (temp): 15 models pinned one at a time in a shuffled order; every partial file holds
     exactly the frozen pin_ckpts_s6rq entries of the models pinned so far; after the 15th the frozen pins() is equal and the
     frozen writer reports "unchanged"; re-pinning is "unchanged"; refused (file untouched): a changed checkpoint of a pinned
     model, no / failing check_s6rq_train.json, status not complete, a smoke run, no checkpoint in [1,000,000, 1,050,000).
  b. eval_s6rq_one: a partial pins file passes its load_pins (the frozen one refuses it; a full file goes to the frozen one);
     a bad entry is refused; eval_s6rq.run hands the frozen eval_s6j.run the pin of a pinned model (stubbed, no GPU) and
     refuses a model that is not pinned; amendment files in the code hashes; --check-pins; analyze_s6rq --smoke on synthetic
     smoke shards of base + Aq with partial pins (the frozen load_pins fails there).
  c. run_s6rq_eval_one.sh (fed on stdin, path never on a command line): bash -n; text parity with the frozen eval driver
     (launcher, offline env, exclusion pattern and function, Kit copy); dry runs: base, base smoke, Aq seed 1, Aq smoke,
     skip / partial stop; refusals: missing smoke shard, model not pinned, no pins file, bad arguments.
  d. every file of this folder that existed before is unchanged (sha256), git status of the folder shows only the new files,
     nothing written under runs/study6/rlood_cup_h10.
Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/rlood_cup_h10/test_s6rq_amend1.py > results/study6/rlood_cup_h10/test_s6rq_amend1_output.txt 2>&1
"""
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NEW = {"AMENDMENT_1_order_20261218.md", "pin_one_s6rq.py", "eval_s6rq_one.py", "run_s6rq_eval_one.sh", "test_s6rq_amend1.py",
       "test_s6rq_amend1_output.txt"}
OLD_FILES = sorted(p for p in HERE.rglob("*") if p.is_file() and p.name not in NEW and "__pycache__" not in p.parts)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


BEFORE = {p: sha(p) for p in OLD_FILES}
RUNS = ROOT / "runs/study6/rlood_cup_h10"
RUNS_BEFORE = sorted(str(p) for p in RUNS.glob("*"))

sys.path.insert(0, str(HERE))
import test_s6rq as TS  # noqa: E402  (Isaac stubs via test_s6j; synthetic shard writers)
import pin_ckpts_s6rq as PC  # noqa: E402
import pin_one_s6rq as PO  # noqa: E402
import eval_s6rq_one as EW  # noqa: E402
import eval_s6rq as Q  # noqa: E402
import analyze_s6rq as A  # noqa: E402

E, raises = Q.E, TS.raises
TMP = Path("/tmp/claude-1000/s/783649958788/scratchpad/s6rq_amend1_test")
EVAL_ONE = "run_" + "s6rq_eval_one.sh"  # spelled apart, never on a command line
EVAL_FROZEN = "run_" + "s6rq_eval_shared.sh"
TRAIN_FROZEN = "run_" + "s6rq_train_shared.sh"
MODELS = [(g, k) for g in ("Aq", "ALq", "AFq") for k in (1, 2, 3, 4, 5)]


def nm(g, k):
    return f"{PO.PREFIX[g]}_s{k}"


def fake_run(root: Path, g: str, k: int, steps=(950016, 1000192, 1050112), check=True, status="complete", smoke=False):
    run = root / PC.RUN_REL / nm(g, k)
    (run / "ckpt").mkdir(parents=True, exist_ok=True)
    (run / "status.json").write_text(json.dumps({"stopped": status, "smoke": smoke}))
    if check:
        (run / "check_s6rq_train.json").write_text(json.dumps({"pass": check == True, "name": nm(g, k), "smoke": smoke}))  # noqa: E712
    for s in steps:
        (run / f"ckpt/step_{s:08d}.pt").write_bytes(f"{g}{k}{s}".encode())
    return run


# ---------------- a. pin_one ----------------
def test_pin_one():
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        root, pins = Path(tmp), Path(tmp, "CKPT_PINS_s6rq.json")
        for g, k in MODELS:
            fake_run(root, g, k)
        order = MODELS[:]
        random.Random(18).shuffle(order)
        done = []
        for g, k in order:
            line = PO.main(["--group", g, "--seed", str(k)], root=root, path=pins)
            done.append(nm(g, k))
            assert f"{nm(g, k)} pinned (step 1000192" in line and f"{len(done)} of 15 models pinned" in line, line
            d = json.loads(pins.read_text())
            full = PC.pins(root)
            assert set(d["ckpts"]) == set(d["runs"]) == set(done)
            assert all(d[p][n] == full[p][n] for p in ("runs", "ckpts") for n in done) and d["what"] == full["what"]
        assert PC.PREFIXES == ("Aq1000h", "ALq1000h", "AFq1000h") and PC.P.SEEDS == (1, 2, 3, 4, 5)  # restored
        assert json.loads(pins.read_text()) == PC.pins(root)
        assert PC.P.write(PC.pins(root), pins) == "unchanged"  # the frozen writer: same text
        txt = pins.read_text()
        assert "unchanged" in PO.main(["--group", "ALq", "--seed", "3"], root=root, path=pins) and pins.read_text() == txt
        # refusals, file untouched
        (root / PC.RUN_REL / "Aq1000h_s2/ckpt/step_01000192.pt").write_bytes(b"other")
        assert raises(lambda: PO.main(["--group", "Aq", "--seed", "2"], root=root, path=pins)) and pins.read_text() == txt
        part = Path(tmp, "part.json")
        for kw in ({"check": None}, {"check": False}, {"status": "error"}, {"smoke": True}, {"steps": (950016, 1050112)}):
            shutil.rmtree(root / PC.RUN_REL / "AFq1000h_s4")
            fake_run(root, "AFq", 4, **kw)
            assert raises(lambda: PO.main(["--group", "AFq", "--seed", "4"], root=root, path=part), Exception) and not part.exists(), kw
        assert raises(lambda: PO.main(["--group", "A", "--seed", "1"], root=root, path=part), SystemExit)
        assert raises(lambda: PO.main(["--group", "Aq", "--seed", "6"], root=root, path=part), SystemExit)
    print("a pin_one ok: 15 fake models pinned one at a time (shuffled order); every partial file = the frozen "
          "pin_ckpts_s6rq entries of the models so far; after the 15th == frozen pins() and the frozen writer says unchanged; "
          "re-pin unchanged; refused with the file untouched: changed checkpoint of a pinned model, no / failing health "
          "check, status not complete, smoke run, no checkpoint in [1,000,000, 1,050,000), bad group / seed")


# ---------------- b. eval path with partial pins ----------------
def partial_pins(t: Path, names) -> Path:
    full = json.loads(TS.fake_pins(t).read_text())
    p = t / "partial.json"
    p.write_text(json.dumps({"ckpts": {n: full["ckpts"][n] for n in names}}))
    return p


def test_eval_partial():
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        t = Path(tmp)
        EW.patch()
        assert Q.load_pins is EW.load_pins and set(EW.AMEND_CODE) <= set(Q.OWN_CODE)
        assert all((ROOT / f).is_file() for f in Q.OWN_CODE)
        full = TS.fake_pins(t)
        assert EW.load_pins(full) == EW.FROZEN_LOAD_PINS(full)
        pins = partial_pins(t, ["Aq1000h_s1", "Aq1000h_s2"])
        assert raises(lambda: EW.FROZEN_LOAD_PINS(pins))
        assert set(EW.load_pins(pins)) == {"Aq1000h_s1", "Aq1000h_s2"}
        for bad in ({"tag": "p900k"}, {"ckpt_sha256": "x"}, {"ckpt_rel": "runs/study6/rlood_cup_h10/train/Aq1000h_s2/ckpt/a.pt"}):
            d = json.loads(pins.read_text())
            d["ckpts"]["Aq1000h_s1"][0].update(bad)
            Path(t, "bad.json").write_text(json.dumps(d))
            assert raises(lambda: EW.load_pins(Path(t, "bad.json"))), bad
        Path(t, "bad.json").write_text(json.dumps({"ckpts": {"Ao1000h_s1": json.loads(pins.read_text())["ckpts"]["Aq1000h_s1"]}}))
        assert raises(lambda: EW.load_pins(Path(t, "bad.json")))
        Path(t, "bad.json").write_text(json.dumps({"ckpts": {}}))
        assert raises(lambda: EW.load_pins(Path(t, "bad.json")))
        assert EW.main(["--check-pins", str(pins), "Aq1000h_s1", "Aq1000h_s2"]) == 0
        assert EW.main(["--check-pins", str(pins), "Aq1000h_s1", "Aq1000h_s3"]) == 1
        calls, load_items, sj_run, part6a = [], Q.MQ.load_items, Q.WG.sj_run, Q.T.run_part6a
        Q.MQ.load_items = lambda: (["items"], "results/study6/rlood_cup_h10/conds/x.json", "f" * 64)
        Q.WG.sj_run = lambda: (lambda *a: calls.append((a, Q.SJ.MODES, dict(Q.SJ.ckpt(a[0])))))
        Q.T.run_part6a = lambda *a: calls.append(("6a", a))
        ckpt0 = dict(Q.EF.CKPT)
        try:
            Q.run("Aq", 2, 2, False, "cache/k", pins)
            Q.run("Aq", 1, 1, True, "cache/k", pins)
            assert raises(lambda: Q.run("ALq", 1, 1, False, "cache/k", pins), KeyError)
            assert raises(lambda: Q.run("Aq", 3, 1, False, "cache/k", pins), KeyError)
        finally:
            Q.MQ.load_items, Q.WG.sj_run, Q.T.run_part6a = load_items, sj_run, part6a
            Q.EF.CKPT.clear()
            Q.EF.CKPT.update(ckpt0)
        (a1, m1, c1), (a2, _, c2) = calls
        assert a1[:3] == (2, "det", 2) and a1[6] == Q.out_dir("Aq", 2, 2, False) and m1 == E.MODES3 and c1 == E.pin("Aq", 2)
        assert c1["ckpt_rel"] == "runs/study6/rlood_cup_h10/train/Aq1000h_s2/ckpt/step_01000192.pt"
        assert a2[:3] == (1, "det", 1) and a2[-1] is True and c2 == E.pin("Aq", 1)
        assert set(EW.AMEND_CODE) <= set(Q.T.CODE_TO_HASH)
        # analyze_s6rq --smoke with partial pins: base + Aq smoke shards only
        sconds, _, ssha = TS.J.load_conds(True)
        sm = t / "smoke"
        TS.TR.fake_base_shard(sm / "base_r1", 1, 3, 2, sconds, ssha, smoke=True)
        Q.install(pins)
        TS.model_shard(sm / "Aq1000h_s1_r1", "Aq", 1, 1, {m: (2, 1) for m in E.GROUPS["Aq"]["modes"]}, sconds, ssha, True)
        assert A.EQ is Q and A.smoke(sm, pins) == 0
        Q.load_pins = EW.FROZEN_LOAD_PINS
        try:
            assert raises(lambda: A.smoke(sm, pins))
        finally:
            Q.load_pins = EW.load_pins
    print("b eval partial pins ok: partial file accepted by eval_s6rq_one.load_pins (frozen load_pins refuses it; a full file "
          "goes to the frozen one), bad entries / other names / empty refused; --check-pins 0 / 1; eval_s6rq.run hands the "
          "stubbed frozen eval_s6j.run the pin of Aq s2 (r2) and Aq s1 (smoke), KeyError for unpinned ALq s1 / Aq s3; "
          "amendment files in the code hashes; analyze_s6rq --smoke (base + Aq) ok with partial pins, fails with the frozen loader")


# ---------------- c. driver ----------------
def drv(*args, env=None):
    with open(HERE / EVAL_ONE) as f:
        r = subprocess.run(["bash", "-s", "--", *args], stdin=f, capture_output=True, text=True, cwd=ROOT, env=env)
    return r, [x.split(" ", 2)[2] for x in r.stdout.splitlines()]


def done_shard(d: Path, nmodes: int, key="modes"):
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"stopped": "complete", "termination_mismatch": 0,
                                               key: [{"termination_mismatch": 0}] * nmodes}))


def test_driver():
    import os
    txt = (HERE / EVAL_ONE).read_text()
    frz, trn = (HERE / EVAL_FROZEN).read_text(), (HERE / TRAIN_FROZEN).read_text()
    with open(HERE / EVAL_ONE) as f:
        r = subprocess.run(["bash", "-n"], stdin=f, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    block = lambda s, start: s[s.index(start):s.index("\n}\n", s.index(start)) + 3]  # noqa: E731
    for start in ("others() {", "shard_done() {", "nmodes() {"):
        assert block(txt, start) == block(frz, start), start
    assert block(txt, "others() {") == block(trn, "others() {")
    for line in ("DRIVERS='results/study[3456]/[A-Za-z0-9_]+/(run|chain)_[A-Za-z0-9_]*\\.sh'", "NEED_FREE_MIB=14000",
                 "export HF_HUB_OFFLINE=1", "export TRANSFORMERS_OFFLINE=1", "unset CUDA_VISIBLE_DEVICES",
                 "GPU_LAUNCHER=results/study6/common/run_gpu_s6_shared.py", "PY=$PY",
                 "  mkdir -p \"$K\" && cp -a cache/kit/cache cache/kit/data \"$K\"/"):
        assert line in txt and line in frz, line
    launch = [y for y in txt.splitlines() if '"$GPU_LAUNCHER" "$L"' in y]
    assert len(launch) == 1 and launch[0].lstrip().startswith("env -u CUDA_VISIBLE_DEVICES HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1")
    assert '"$D/eval_s6rq_one.py" "$@" --kit "$K"' in txt and not re.search(r"CUDA_VISIBLE_DEVICES=[0-9]", txt)
    pat = re.compile(r"results/study[3456]/[A-Za-z0-9_]+/(run|chain)_[A-Za-z0-9_]*\.sh")
    assert pat.search(f"results/study6/rlood_cup_h10/{EVAL_ONE}")  # the other drivers see it, it sees them
    assert not pat.search("results/study6/rlood_cup_h10/pin_one_s6rq.py results/study6/rlood_cup_h10/eval_s6rq_one.py scripts/env_sim.sh")
    for m in re.findall(r'"\$D/([A-Za-z0-9_.]+)"', txt):
        assert (HERE / m).exists() or m in ("CKPT_PINS_s6rq.json", "test_s6rq_amend1_output.txt"), m
    with tempfile.TemporaryDirectory(dir=TMP) as tmp:
        t = Path(tmp)
        pins = partial_pins(t, ["Aq1000h_s1"])
        env = {**os.environ, "S6RQ_DRY_PINS": str(pins)}
        od = t / "od"
        r, lines = drv("--group", "base", "--smoke", "--dry-run", str(od), env=env)
        assert r.returncode == 0 and lines == ["s6rq_eval_smoke_base_r1: would run (--group base --seed 1 --rep 1 --smoke)",
                                               "S6RQ eval-one smoke dry run: group base, seeds 1, 1 would run, 0 skipped"], lines
        r, lines = drv("--group", "base", "--dry-run", str(od), env=env)
        assert r.returncode == 1 and lines[-1].startswith("the base smoke shard") and lines[-1].endswith("; stop"), lines
        done_shard(od / "eval_smoke/base_r1", 1, "evaluations")
        r, lines = drv("--group", "base", "--dry-run", str(od), env=env)
        assert r.returncode == 0 and lines == [f"s6rq_eval_base_r{r_}: would run (--group base --seed 1 --rep {r_})" for r_ in (1, 2)] + \
            ["S6RQ eval-one dry run: group base, seeds 1, 2 would run, 0 skipped"], lines
        r, lines = drv("--group", "Aq", "--smoke", "--dry-run", str(od), env=env)
        assert r.returncode == 0 and lines[0].startswith("eval_s6rq_one --check-pins: 1 of 15 models pinned") and lines[1:] == [
            "s6rq_eval_smoke_Aq_s1_r1: would run (--group Aq --seed 1 --rep 1 --smoke)",
            "S6RQ eval-one smoke dry run: group Aq, seeds 1, 1 would run, 0 skipped"], lines
        r, lines = drv("--group", "Aq", "--seeds", "1", "--dry-run", str(od), env=env)
        assert r.returncode == 1 and lines[-1].startswith("the Aq smoke shard"), lines
        done_shard(od / "eval_smoke/Aq1000h_s1_r1", 3)
        r, lines = drv("--group", "Aq", "--seeds", "1", "--dry-run", str(od), env=env)
        assert r.returncode == 0 and lines[1:] == [f"s6rq_eval_Aq_s1_r{r_}: would run (--group Aq --seed 1 --rep {r_})" for r_ in (1, 2)] + \
            ["S6RQ eval-one dry run: group Aq, seeds 1, 2 would run, 0 skipped"], lines
        done_shard(od / "eval/Aq1000h_s1_r1", 3)
        r, lines = drv("--group", "Aq", "--seeds", "1", "--dry-run", str(od), env=env)
        assert r.returncode == 0 and lines[1] == "s6rq_eval_Aq_s1_r1: already complete; skipped" and lines[-1].endswith("1 would run, 1 skipped"), lines
        done_shard(od / "eval/Aq1000h_s1_r2", 4)
        r, lines = drv("--group", "Aq", "--seeds", "1", "--dry-run", str(od), env=env)
        assert r.returncode == 1 and lines[-1].endswith("(partial shard hard stop); stop"), lines
        # pins refusals
        for seeds in ("2", "1,2"):
            r, lines = drv("--group", "Aq", "--seeds", seeds, "--dry-run", str(od), env=env)
            assert r.returncode == 1 and lines[-1].startswith("pins: ") and "missing" in lines[-1], lines
        r, lines = drv("--group", "ALq", "--smoke", "--dry-run", str(od), env=env)
        assert r.returncode == 1 and lines[-1].startswith("pins: ALq1000h_s1 not all pinned"), lines
        r, lines = drv("--group", "Aq", "--seeds", "1", "--dry-run", str(od), env={**env, "S6RQ_DRY_PINS": str(t / "none.json")})
        assert r.returncode == 1 and lines[-1].startswith("no pins file"), lines
        for bad in ([], ["--group", "all"], ["--group", "Aq"], ["--group", "base", "--seeds", "1"], ["--group", "Aq", "--smoke", "--seeds", "1"],
                    ["--group", "Aq", "--seeds", "2,1"], ["--group", "Aq", "--seeds", "6"], ["--group", "A", "--seeds", "1"], ["--dry-run"]):
            r, _ = drv(*bad, env=env)
            assert r.returncode == 1 and "usage: run_s6rq_eval_one.sh" in r.stdout and r.stdout.strip().endswith("; stop"), (bad, r.stdout)
    print("c driver ok: bash -n; others() / shard_done() / nmodes() identical to the frozen eval driver (others() also to the "
          "frozen train driver), same exclusion pattern (matches this driver; not the .py helpers), launcher, offline env on the "
          "one launch line, Kit copy; dry runs: base smoke (1), base (2, after its smoke), Aq smoke (1), Aq seed 1 (2, after its "
          "smoke), skip, partial stop; refused: missing smoke shard, model not pinned (Aq s2, ALq s1), no pins file, bad args")


# ---------------- d. frozen ----------------
def test_frozen():
    aft = {p: sha(p) for p in OLD_FILES}
    assert aft == BEFORE, [str(p) for p in OLD_FILES if aft[p] != BEFORE[p]]
    st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", str(HERE)], cwd=ROOT, capture_output=True,
                        text=True).stdout.splitlines()
    assert all(x.startswith("?? ") and Path(x[3:]).name in NEW for x in st), st
    assert subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(HERE)], cwd=ROOT).returncode == 0
    assert not (HERE / "CKPT_PINS_s6rq.json").exists()
    assert sorted(str(p) for p in RUNS.glob("*")) == RUNS_BEFORE, "the tests wrote under runs/study6/rlood_cup_h10"
    for f in NEW - {"test_s6rq_amend1_output.txt"}:
        assert not any(w in (HERE / f).read_text() for w in TS.TJ.SEALED_WORDS), f"{f} names a blind set"
    print(f"d frozen ok: {len(OLD_FILES)} existing files of this folder sha256 unchanged, git diff HEAD empty, only the new files "
          "untracked, no CKPT_PINS_s6rq.json written here, nothing written under runs/study6/rlood_cup_h10, no blind-set names")


if __name__ == "__main__":
    TMP.mkdir(parents=True, exist_ok=True)
    test_pin_one()
    test_eval_partial()
    test_driver()
    test_frozen()
    print("ALL OK")
