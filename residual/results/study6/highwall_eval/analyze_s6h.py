"""Study 6 high-wall evaluation, analysis (CPU). Descriptive, uncorrected.

Reads the 40 shards under runs/study6/highwall_eval/test/ through the frozen readers (analyze_s6f.row_result / read_entry,
analyze_s6j.block_result: status complete, every termination_mismatch 0, conds sha256 == the pinned 18 cm test file, smoke
false, eval json / dec_log sha256 == status.json, episode ids == the test file's), checks that every shard names exactly
the CKPT_PINS.json checkpoints, and writes runs/study6/highwall_eval/analysis_s6h.json:
  a. "never saw high walls" (runs/study6/fixed_wall/test/analysis_s6f.json) vs "saw high walls" (this run)
     per model: all / near / far, per seed; difference = new 5-seed mean - old 5-seed mean, 95% Welch interval
     (independent trainings, no pairing). Joint model: new 600k vs old 600k row (a separate 600k training), new 900k vs old
     900k (same step), new 1,000k vs old 900k.
  b. six-cell gate table of the new two-stage models + the five same-seed paired differences of analyze_s6f.PAIRS
     (analyze_s6f.paired, t(4)), next to the fixed-wall values.
  c. evaluation gate on the new joint model @1,000k: analyze_s6j.block_result + verdict per block (det, stoch), next to the
     old 900k result (runs/study6/joint_gate/analysis_s6j.json; reported as missing if absent); det r1 always_on vs the J
     shard's 1,000k count per model.
  d. 10-cell success, outcome counts, furthest stage of failures, evaluation-gate on-rate (lcb05 rows).
  e. dev set (f5b_dev_n120, walls 4-14 cm): the training runs' own dev evaluations, new vs old at matching steps; old runs
     not found are listed, never guessed.
--check-jg-r1 K: the driver's stop check (exit 1 if |JG det r1 always_on - J 1,000k| > 24 for model K).

Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/highwall_eval/analyze_s6h.py [--check-jg-r1 K]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import json  # noqa: E402
import math  # noqa: E402

from scipy import stats  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/fixed_wall"))
sys.path.insert(0, str(ROOT / "results/study6/joint_gate"))
sys.path.insert(0, str(HERE))
import analyze_s6f as AN  # noqa: E402
import analyze_s6j as AJ  # noqa: E402
import eval_s6h_test as E  # noqa: E402

SJ = E.SJ
TEST_ROOT = ROOT / E.OUT_REL[False]
OUT_DIR = ROOT / "runs/study6/highwall_eval"
TRAIN_ROOT = ROOT / "runs/study6/highwall_train"
OLD_REF = ROOT / "runs/study6/fixed_wall/test/analysis_s6f.json"
OLD_JG = ROOT / "runs/study6/joint_gate/analysis_s6j.json"
DEV_SHA = "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718"  # results/study4/conds/f5b_dev_n120.json
R1_TOL = AJ.R1_TOL
SEEDS = E.SEEDS
ZONES = ("all", "near", "far")
# new row -> (shard prefix, kind, tag or mode_dir, plain words, fixed-wall row it is compared with, plain words of that row)
ROWS = {
    "A600": ("A1000h", "tag", "p600k", "共同訓練（看過高牆），第 60 萬步存檔", "A600", "共同訓練 60 萬步（另一次只訓練到 60 萬步）"),
    "A900": ("A1000h", "tag", "p900k", "共同訓練（看過高牆），第 90 萬步存檔", "A900", "共同訓練 90 萬步（同步數）"),
    "A1000": ("A1000h", "tag", "p1000k", "共同訓練（看過高牆），第 100 萬步存檔", "A900", "共同訓練 90 萬步（舊模型最後一步）"),
}
for _r, _pre in (("C_on", "CDh"), ("C_lcb", "CDh"), ("D_on", "Dh"), ("D_lcb", "Dh"), ("Dl_on", "CDh"), ("Dl_lcb", "CDh")):
    ROWS[_r] = (_pre, *AN.ROWS[_r][1:], _r, "同一方法、同一種評估")  # same mode folder names as the fixed-wall test
# dev comparison: (plain words, new arm, old arm or None, nominal step)
DEV = (("共同訓練 60 萬步", "A1000h", "A900", 600000), ("共同訓練 90 萬步", "A1000h", "A900", 900000),
       ("共同訓練 100 萬步", "A1000h", None, 1000000), ("第一階段（只有 DSRL）30 萬步", "S1h", "S1", 300000),
       ("兩階段無閘門 30 萬步", "Ch", "C", 300000), ("兩階段訓練寬鬆閘門 30 萬步", "Dh", "D", 300000),
       ("兩階段訓練保守閘門 30 萬步", "Dlcb05h", "Dlcb05", 300000))


# ---------------- pure statistics ----------------

def welch(new: list, old: list) -> dict:
    """new mean - old mean (rates), 95% Welch interval (Welch-Satterthwaite df); descriptive, uncorrected."""
    n1, n2 = len(new), len(old)
    m1, m2 = sum(new) / n1, sum(old) / n2
    v1 = sum((x - m1) ** 2 for x in new) / (n1 - 1)
    v2 = sum((x - m2) ** 2 for x in old) / (n2 - 1)
    se = math.sqrt(v1 / n1 + v2 / n2)
    d = m1 - m2
    if se == 0:
        return {"diff": d, "new_mean": m1, "old_mean": m2, "se": 0.0, "df": None, "ci95": [d, d]}
    df = se ** 4 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    h = float(stats.t.ppf(0.975, df)) * se
    return {"diff": d, "new_mean": m1, "old_mean": m2, "se": se, "df": df, "ci95": [d - h, d + h]}


def seed_rates(row: dict, zone: str) -> list:
    return [v[zone][0] / v[zone][1] for v in row["per_seed"].values()]


# ---------------- reading ----------------

def _status(d: Path) -> dict:
    return json.loads((d / "status.json").read_text())


def check_pins(root: Path, pins: dict) -> int:
    """Every shard names exactly the pinned checkpoints (and stage 1); returns the number of shards checked."""
    n = 0
    for k in SEEDS:
        st = _status(root / E.shard_name("J", k))
        got = [{x: e[x] for x in ("ckpt_rel", "ckpt_sha256")} for e in st["evaluations"]]
        assert [e["tag"] for e in st["evaluations"]] == list(E.J_TAGS) and got == [
            {x: c[x] for x in ("ckpt_rel", "ckpt_sha256")} for c in pins[f"A1000h_s{k}"]], f"J s{k}: checkpoints != pins"
        for g in ("D", "CD"):
            j = E.job(g, k, pins)
            st = _status(root / E.shard_name(g, k))
            want = [{"arm": m["arm"], "ckpt_rel": m["checkpoint"]["ckpt_rel"], "ckpt_sha256": m["checkpoint"]["ckpt_sha256"]}
                    for m in j["models"]]
            assert st["models"] == want and st["stage1_ckpt_sha256"] == j["stage1"]["ckpt_sha256"], f"{g} s{k}: != pins"
        (c,) = [c for c in pins[f"A1000h_s{k}"] if c["tag"] == "p1000k"]
        for b, reps in SJ.BLOCKS.items():
            for r in reps:
                st = _status(root / E.shard_name("JG", k, b, r))
                assert st["checkpoint"] == {x: c[x] for x in E.CK_KEYS}, f"JG {b} s{k} r{r}: checkpoint != A1000h p1000k pin"
        n += 3 + sum(map(len, SJ.BLOCKS.values()))
    return n


def dev_point(run: Path, nominal: int) -> dict | None:
    """The run's own dev evaluation at the first eval step in [nominal, nominal + 50,000): strict count / 120."""
    if not (run / "config.yaml").is_file() or not (run / "eval").is_dir():
        return None
    import yaml

    ec = yaml.safe_load((run / "config.yaml").read_text())["eval_conditions"]
    assert ec["sha256"] == DEV_SHA, f"{run}: dev evaluation set {ec['path']} is not f5b_dev_n120"
    pts = sorted(int(p.stem[5:]) for p in (run / "eval").glob("eval_*.json"))
    s = next((s for s in pts if nominal <= s < nominal + 50000), None)
    if s is None:
        return None
    summ = json.loads((run / "eval" / f"eval_{s:08d}.json").read_text())["summary"]
    assert summ["n"] == 120 and summ["termination_mismatch"] == 0, f"{run} eval {s}: n / mismatch"
    return {"run": str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run), "step": s,
            "k": sum(o == "strict" for o in summ["per_condition_outcome"]), "n": 120}


def old_dev_dir(arm: str, k: int) -> Path:
    """Where the old (4-14 cm) runs live: results/study5/phase2_test/ckpt_inventory_s5t.json and runs/study6/train_a900."""
    if arm == "A900":
        return ROOT / f"runs/study6/train_a900/A900_s{k}"
    if arm == "Dlcb05" or k >= 4:
        return ROOT / f"runs/study5/phase2_train/{arm}_s{k}"
    return ROOT / f"runs/study4/gate2/{arm}_s{k}"


def dev_compare(train_root: Path = TRAIN_ROOT) -> tuple[list, list]:
    rows, missing = [], []
    for lab, new, old, nom in DEV:
        r = {"label": lab, "nominal_step": nom, "new": {}, "old": {} if old else None}
        for k in SEEDS:
            p = dev_point(train_root / f"{new}_s{k}", nom)
            assert p is not None, f"new run {new}_s{k}: no dev evaluation at {nom}"
            r["new"][f"s{k}"] = p
            if old:
                q = dev_point(old_dev_dir(old, k), nom)
                if q is None:
                    missing.append(f"{old}_s{k} @ {nom} ({old_dev_dir(old, k).relative_to(ROOT)})")
                r["old"][f"s{k}"] = q
        nr = [v["k"] / v["n"] for v in r["new"].values()]
        orr = [v["k"] / v["n"] for v in (r["old"] or {}).values() if v]
        r["new_mean"] = sum(nr) / len(nr)
        r["welch_new_minus_old"] = welch(nr, orr) if len(orr) == len(SEEDS) else None
        rows.append(r)
    return rows, missing


def analyze(root: Path = TEST_ROOT, train_root: Path = TRAIN_ROOT, old_ref: Path = OLD_REF, old_jg: Path = OLD_JG,
            pins: dict | None = None) -> dict:
    pins = pins or E.load_pins()
    conds, cpath, csha = SJ.load_conds(False)
    ids = [int(c["id"]) for c in conds]
    cell = {int(c["id"]): int(c["cell"]) for c in conds}
    n_checked = check_pins(root, pins)
    old = json.loads(Path(old_ref).read_text())
    assert old["conds"]["sha256"] == csha == SJ.TEST_SHA and old["wall_height_mm"] == SJ.MM

    rows = {r: AN.row_result({k: root / f"{pre}_s{k}" for k in SEEDS}, kind, key, csha, ids, cell.__getitem__)
            for r, (pre, kind, key, *_rest) in ROWS.items()}
    assert all(isinstance(v, dict) for v in rows.values()), "a row was not run"
    cmp_ = {}
    for r, (*_x, o, _ol) in ROWS.items():
        orow = old["rows"][o]
        cmp_[r] = {"old_row": o, **{z: welch(seed_rates(rows[r], z), seed_rates(orow, z)) for z in ZONES},
                   "old_per_seed": [v["all"][0] for v in orow["per_seed"].values()],
                   "new_per_seed": [v["all"][0] for v in rows[r]["per_seed"].values()]}
    pairs = {n: AN.paired(rows[a]["seed_rate_all"], rows[b]["seed_rate_all"]) for n, (a, b, _) in AN.PAIRS.items()}

    jg = {b: AJ.block_result(root / "JG", b, csha, ids, cell) for b in SJ.BLOCKS}
    r1 = {f"s{k}": [jg["det"]["modes"]["always_on"]["per_seed"][f"s{k}r1"]["all"][0],
                    rows["A1000"]["per_seed"][f"s{k}"]["all"][0]] for k in SEEDS}
    old_jg_res = None
    if Path(old_jg).is_file():
        oj = json.loads(Path(old_jg).read_text())
        assert oj["conds"]["sha256"] == csha
        old_jg_res = {b: {"pooled": {m: oj["blocks"][b]["modes"][m]["pooled"]["all"] for m in SJ.MODES},
                          "paired": oj["blocks"][b]["paired_lcb05_minus_always_on"]} for b in SJ.BLOCKS}
    dev, missing = dev_compare(train_root)
    return {"what": "S6 high-wall evaluation analysis; descriptive, uncorrected",
            "conds": {"path": cpath, "sha256": csha, "n": len(conds)}, "shards_pin_checked": n_checked,
            "old_ref": {"path": str(Path(old_ref).relative_to(ROOT)) if Path(old_ref).is_relative_to(ROOT) else str(old_ref),
                        "sha256": AN.sha256_file(old_ref)},
            "rows": rows, "new_vs_old": cmp_, "pairs": pairs, "old_pairs": old["pairs"],
            "old_pooled": {o: old["rows"][o]["pooled"] for o in sorted({v[4] for v in ROWS.values()})},
            "joint_gate": {"blocks": jg, "det_r1_always_on_vs_J_1000k": r1, "old_900k": old_jg_res},
            "dev": dev, "dev_old_missing": missing}


def check_jg_r1(k: int, root: Path = TEST_ROOT) -> tuple[int, int, bool]:
    conds, _, csha = SJ.load_conds(False)
    ids = [int(c["id"]) for c in conds]
    g, _ = AN.read_entry(root / E.shard_name("JG", k, "det", 1), "mode", "always_on", csha, ids)
    j, _ = AN.read_entry(root / E.shard_name("J", k), "tag", "p1000k", csha, ids)
    n, ref = (sum(x["outcome"] == "strict" for x in e) for e in (g, j))
    return n, ref, abs(n - ref) <= R1_TOL


def _pp(x: float) -> str:
    return f"{100 * x:+.1f}"


def _ci(c: list) -> str:
    return f"[{_pp(c[0])}, {_pp(c[1])}]"


def main(argv=None, root: Path = TEST_ROOT, out_dir: Path = OUT_DIR, **kw):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        assert len(argv) == 2 and argv[0] == "--check-jg-r1", "usage: analyze_s6h.py [--check-jg-r1 K]"
        k = int(argv[1])
        n, ref, ok = check_jg_r1(k, root)
        print(f"check-jg-r1 A1000h_s{k}: JG det r1 always_on {n}/240 vs J 1,000k {ref}/240, diff {n - ref:+d} (limit {R1_TOL}) "
              + ("ok" if ok else "EXCEEDED"))
        return 0 if ok else 1
    a = analyze(root, **kw)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis_s6h.json").write_text(json.dumps(a, indent=1) + "\n")
    w = a["new_vs_old"]["A1000"]["all"]
    print(f"analyze_s6h: {a['shards_pin_checked']} shards pin-checked; joint 1,000k vs old 900k {_pp(w['diff'])} pp {_ci(w['ci95'])}; "
          f"dev old missing {len(a['dev_old_missing'])} -> {out_dir / 'analysis_s6h.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
