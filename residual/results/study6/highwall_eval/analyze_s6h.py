"""Study 6 high-wall evaluation, analysis (CPU; DESIGN_highwall_eval_20261211.md section 7). Descriptive, uncorrected.

Reads the 40 shards under runs/study6/highwall_eval/test/ through the frozen readers (analyze_s6f.row_result / read_entry,
analyze_s6j.block_result: status complete, every termination_mismatch 0, conds sha256 == the pinned 18 cm test file, smoke
false, eval json / dec_log sha256 == status.json, episode ids == the test file's), checks that every shard names exactly
the CKPT_PINS.json checkpoints, and writes runs/study6/highwall_eval/analysis_s6h.json + report_s6h_fragment.md:
  a. "never saw high walls" (12/10, results/study6/fixed_wall/results_h180/analysis_s6f.json) vs "saw high walls" (this run)
     per model: all / near / far, per seed; difference = new 5-seed mean - old 5-seed mean, 95% Welch interval
     (independent trainings, no pairing). Joint model: new 600k vs old 600k row (a separate 600k training), new 900k vs old
     900k (same step), new 1,000k vs old 900k (the user's main result).
  b. six-cell gate table of the new two-stage models + the five same-seed paired differences of analyze_s6f.PAIRS
     (analyze_s6f.paired, t(4)), next to the 12/10 values.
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
OLD_REF = ROOT / "results/study6/fixed_wall/results_h180/analysis_s6f.json"
OLD_JG = ROOT / "runs/study6/joint_gate/analysis_s6j.json"
DEV_SHA = "23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718"  # results/study4/conds/f5b_dev_n120.json
R1_TOL = AJ.R1_TOL
SEEDS = E.SEEDS
ZONES = ("all", "near", "far")
# new row -> (shard prefix, kind, tag or mode_dir, plain words, 12/10 row it is compared with, plain words of that row)
ROWS = {
    "A600": ("A1000h", "tag", "p600k", "共同訓練（看過高牆），第 60 萬步存檔", "A600", "共同訓練 60 萬步（另一次只訓練到 60 萬步）"),
    "A900": ("A1000h", "tag", "p900k", "共同訓練（看過高牆），第 90 萬步存檔", "A900", "共同訓練 90 萬步（同步數）"),
    "A1000": ("A1000h", "tag", "p1000k", "共同訓練（看過高牆），第 100 萬步存檔", "A900", "共同訓練 90 萬步（舊模型最後一步）"),
}
for _r, _pre in (("C_on", "CDh"), ("C_lcb", "CDh"), ("D_on", "Dh"), ("D_lcb", "Dh"), ("Dl_on", "CDh"), ("Dl_lcb", "CDh")):
    ROWS[_r] = (_pre, *AN.ROWS[_r][1:], _r, "同一方法、同一種評估")  # same mode folder names as 12/10
GATE6 = (("C", "無閘門"), ("D", "訓練寬鬆閘門"), ("Dl", "訓練保守閘門"))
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
    return {"what": "S6 high-wall evaluation analysis (DESIGN_highwall_eval_20261211.md section 7); descriptive, uncorrected",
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


# ---------------- report ----------------

_pct = AN._pct


def _pp(x: float) -> str:
    return f"{100 * x:+.1f}"


def _ci(c: list) -> str:
    return f"[{_pp(c[0])}, {_pp(c[1])}]"


def jg_detail(a: dict) -> str:
    """The per-block sections of analyze_s6j.markdown (success, paired difference, gate on-rate, flips, failures), reused."""
    md = AJ.markdown({"conds": a["conds"], "blocks": a["joint_gate"]["blocks"],
                      "det_r1_always_on_vs_20261210": {f"s{k}": [0, 0] for k in SEEDS}})
    body = md[md.index("### 區塊"): md.index("### 甲區塊第 1 輪")].rstrip()
    return body.replace("#### ", "##### ").replace("### 區塊", "#### 區塊")


def markdown(a: dict) -> str:
    rows, cmp_ = a["rows"], a["new_vs_old"]
    L = ["## 讓模型在訓練時看過高牆，再用 18 公分等高牆重測", "",
         f"題目檔 `{a['conds']['path']}`（sha256 `{a['conds']['sha256']}`），和 12/10 晚上同一批 240 題，每組 5 個訓練種子。"
         "「沒看過高牆」＝ 12/10 晚上的成績（訓練時牆高 4–14 公分）；「看過高牆」＝這次重訓的模型（訓練時牆高 4–20 公分，其餘不變）。"
         "評估方式、環境種子和 12/10 逐項相同。成功＝嚴格成功。所有數字都是描述性、未校正。", "",
         "### 1. 沒看過高牆 對 看過高牆", "",
         "差＝看過高牆的 5 個種子平均 減 沒看過的 5 個種子平均（百分點）。兩次訓練是各自獨立的，同一個種子不配對，"
         "區間用 Welch 方法（95%）。", "",
         "| 模型（看過高牆） | 對照（沒看過高牆） | 範圍 | 沒看過 | 看過 | 差 | 95% 區間 |", "| :--- | :--- | :--- | ---: | ---: | ---: | :--- |"]
    old_rows = a["old_pooled"]
    zl = {"all": "全部", "near": "近區（格 0–2）", "far": "遠區（格 3–9）"}
    for r, (_, _, _, lab, o, olab) in ROWS.items():
        for z in ZONES:
            w = cmp_[r][z]
            L.append(f"| {lab if z == 'all' else ''} | {olab if z == 'all' else ''} | {zl[z]} | {_pct(old_rows[o][z])} | "
                     f"{_pct(rows[r]['pooled'][z])} | {_pp(w['diff'])} | {_ci(w['ci95'])} |")
    L += ["", "逐種子（成功題數／240，種子 1–5）：", "", "| 模型 | 沒看過高牆 | 看過高牆 |", "| :--- | :--- | :--- |"]
    for r, (_, _, _, lab, *_x) in ROWS.items():
        L.append(f"| {lab} | {' '.join(map(str, cmp_[r]['old_per_seed']))} | {' '.join(map(str, cmp_[r]['new_per_seed']))} |")
    L += ["", "說明：共同訓練「沒看過」只有 90 萬步，所以第 100 萬步存檔是和舊的 90 萬步比，同時改了牆高範圍和步數；"
          "第 90 萬步存檔才是同步數的比較。舊的 60 萬步成績來自另一次只訓練到 60 萬步的模型，新的 60 萬步是 100 萬步訓練途中的存檔。", "",
          "### 2. 兩階段模型的六格閘門表（看過高牆）", "",
          "| 訓練方式 | 殘差常開 | 加評估時保守閘門 | 12/10 常開 | 12/10 加評估閘門 |", "| :--- | ---: | ---: | ---: | ---: |"]
    for g, lab in GATE6:
        L.append(f"| {lab} | {_pct(rows[g + '_on']['pooled']['all'])} | {_pct(rows[g + '_lcb']['pooled']['all'])} | "
                 f"{_pct(old_rows[g + '_on']['all'])} | {_pct(old_rows[g + '_lcb']['all'])} |")
    L += ["", "同種子配對差（百分點；95% 區間用 t 分布、自由度 4）：", "",
          "| 比較 | 看過高牆 平均差 | 95% 區間 | 逐種子差 | 12/10 平均差 | 12/10 區間 |", "| :--- | ---: | :--- | :--- | ---: | :--- |"]
    for n, (_, _, lab) in AN.PAIRS.items():
        p, q = a["pairs"][n], a["old_pairs"][n]
        L.append(f"| {lab} | {_pp(p['mean'])} | {_ci(p['ci95'])} | {' '.join(_pp(v) for v in p['per_seed'])} | "
                 + (f"{_pp(q['mean'])} | {_ci(q['ci95'])} |" if isinstance(q, dict) else "無 | |"))
    jg = a["joint_gate"]
    L += ["", "### 3. 評估閘門加在看過高牆的共同訓練模型（第 100 萬步存檔）上", "",
          "做法和「評估閘門加在共同訓練 90 萬步模型上」那項評估完全相同：每次決策先問模型自己的 10 個評論家，"
          "有把握（平均好處減半個標準差仍大於 0）才加殘差。確定性演員每個模型 2 輪、隨機演員每個模型 3 輪。", "",
          "| 演員 | 常開 | 加閘門 | 配對差（加閘門 減 常開） | 95% 區間 | 同號模型數 | 事前寫定的說法 | 舊 90 萬步模型：常開 | 加閘門 | 配對差 | 說法 |",
          "| :--- | ---: | ---: | ---: | :--- | ---: | :--- | ---: | ---: | ---: | :--- |"]
    for b, x in jg["blocks"].items():
        p, o = x["paired_lcb05_minus_always_on"], (jg["old_900k"] or {}).get(b)
        old_s = (f"{_pct(o['pooled']['always_on'])} | {_pct(o['pooled']['lcb05'])} | {_pp(o['paired']['mean'])} "
                 f"{_ci(o['paired']['ci95'])} | {o['paired']['verdict']}") if o else "缺 | 缺 | 缺 | 缺"
        L.append(f"| {AJ.BLOCK_LABEL[b]} | {_pct(x['modes']['always_on']['pooled']['all'])} | {_pct(x['modes']['lcb05']['pooled']['all'])} | "
                 f"{_pp(p['mean'])} | {_ci(p['ci95'])} | {p['same_sign_models']}/5 | {p['verdict']} | {old_s} |")
    if jg["old_900k"] is None:
        L += ["", "舊 90 萬步模型的評估閘門結果檔（`runs/study6/joint_gate/analysis_s6j.json`）在分析時不存在，所以右邊幾欄是「缺」。"]
    L += ["", "說法規則（事前寫定）：區間不含 0 且 5 個模型至少 4 個同號，才說「有效果」（正或負）；否則說「看不出效果」。", "",
          "閘門放行比例與題目層級翻轉：", "", "| 演員 | 放行比例 | 常開失敗、加閘門成功 | 常開成功、加閘門失敗 |", "| :--- | ---: | ---: | ---: |"]
    for b, x in jg["blocks"].items():
        L.append(f"| {AJ.BLOCK_LABEL[b]} | {_pct(x['gate_on']['pooled'])} | {x['flips']['on_fail_gate_ok']} | {x['flips']['on_ok_gate_fail']} |")
    L += ["", "各演員的細表（和「評估閘門加在共同訓練 90 萬步模型上」的報告同一套表）：", "", jg_detail(a)]
    L += ["", "確定性演員第 1 輪「常開」和第 1 節第 100 萬步存檔（同一個存檔、同一組環境種子）的成功題數：", "",
          "| 模型 | 評估閘門那輪 | 第 1 節 | 差 |", "| :--- | ---: | ---: | ---: |"]
    for k in SEEDS:
        n, ref = jg["det_r1_always_on_vs_J_1000k"][f"s{k}"]
        L.append(f"| 模型 {k} | {n} | {ref} | {n - ref:+d} |")
    L += ["", "### 4. 10 格成功率（看過高牆，5 個種子合併，%）", "",
          "| 組別 | " + " | ".join(f"格 {i}" for i in range(10)) + " |", "| :--- |" + " ---: |" * 10]
    for r, (_, _, _, lab, *_x) in ROWS.items():
        L.append(f"| {lab} | " + " | ".join(f"{100 * k / n:.0f}" for k, n in (rows[r]["pooled"][f"cell{i}"] for i in range(10))) + " |")
    L += ["", "### 5. 失敗類型與評估閘門放行比例（看過高牆）", "",
          "回合結果：`strict` 嚴格成功、`timeout` 時間到、`fall` 杯子掉落。失敗回合最遠到的階段："
          "0 沒夾到、1 夾到但沒抬過牆頂、2 抬過牆頂但沒越過牆、3 越過牆但沒放進托盤、4 進托盤但不符合嚴格判定。", "",
          "| 組別 | 回合結果 | 失敗回合最遠階段 0/1/2/3/4 | 評估閘門放行比例 |", "| :--- | :--- | :--- | ---: |"]
    for r, (_, _, _, lab, *_x) in ROWS.items():
        x = rows[r]
        st = "/".join(str(x["fail_max_stage"].get(str(i), 0)) for i in range(5))
        g = _pct(x["gate_on"]["pooled"]) if "gate_on" in x else "—"
        L.append(f"| {lab} | {', '.join(f'{k} {v}' for k, v in sorted(x['outcome'].items()))} | {st} | {g} |")
    L += ["", "### 6. 開發集（牆高 4–14 公分隨機，120 題）：擴大牆高範圍有沒有傷到原本範圍內的表現", "",
          "數字是訓練程式自己在訓練途中做的開發集評估（同一批 120 題、同樣的評估方式），取同一個步數。"
          "這批題目只當健康檢查和對照用，沒有拿來挑存檔。差＝看過高牆 減 沒看過（5 個種子平均，百分點，Welch 95% 區間）。", "",
          "| 模型 | 沒看過高牆（逐種子） | 看過高牆（逐種子） | 沒看過 平均 | 看過 平均 | 差 | 95% 區間 |",
          "| :--- | :--- | :--- | ---: | ---: | ---: | :--- |"]
    for r in a["dev"]:
        new = " ".join(str(v["k"]) for v in r["new"].values())
        if r["old"] is None:
            L.append(f"| {r['label']} | 無（舊模型只訓練到 90 萬步） | {new} | — | {100 * r['new_mean']:.1f}% | | |")
            continue
        old = " ".join(str(v["k"]) if v else "缺" for v in r["old"].values())
        w = r["welch_new_minus_old"]
        L.append(f"| {r['label']} | {old} | {new} | " + (f"{100 * w['old_mean']:.1f}% | {100 * w['new_mean']:.1f}% | {_pp(w['diff'])} | "
                                                          f"{_ci(w['ci95'])} |" if w else f"缺 | {100 * r['new_mean']:.1f}% | | |"))
    if a["dev_old_missing"]:
        L += ["", "找不到的舊開發集評估：" + "；".join(a["dev_old_missing"])]
    L += ["", "### 7. 限制", "",
          "- 18 公分這個牆高當初是照「沒看過高牆」的共同訓練模型挑的；這批 240 題 12/10 晚上已經用過，這次是再次使用。",
          "- 原始模型仍然只看過 8–10 公分的牆，沒有重訓。",
          "- 評估閘門用了模擬器的真實牆位置與高度，真機拿不到。",
          "- 沒有可行性探針：沒有任何腳本解法在 18 公分下完成過任務。",
          "- 純殘差、兩階段 60 萬步沒有「看過高牆」的版本。",
          "- 每組只有 5 個種子，區間是描述性的。",
          "- 舊的共同訓練是 90 萬步，這次是 100 萬步；第 90 萬步存檔的比較是同步數，第 100 萬步的比較同時改了牆高範圍和步數。",
          "- 兩次訓練（舊、新）是獨立的，牆高範圍不同，同一個種子不構成配對。",
          "- 共同訓練的三個存檔在同一個模擬器程序裡依序評估（60 萬、90 萬、100 萬步）；12/10 的 90 萬步是單獨一個程序。"]
    return "\n".join(L) + "\n"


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
    (out_dir / "report_s6h_fragment.md").write_text(markdown(a))
    w = a["new_vs_old"]["A1000"]["all"]
    print(f"analyze_s6h: {a['shards_pin_checked']} shards pin-checked; joint 1,000k vs old 900k {_pp(w['diff'])} pp {_ci(w['ci95'])}; "
          f"dev old missing {len(a['dev_old_missing'])} -> {out_dir / 'analysis_s6h.json'}, {out_dir / 'report_s6h_fragment.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
