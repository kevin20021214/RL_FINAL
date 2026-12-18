"""Study 6 fixed-wall add-on, stage 2 analysis (CPU; DESIGN_fixed_wall_stage2_20261210.md section 6).

Reads the shard outputs under runs/study6/fixed_wall/test/h{mm}/ (status.json complete, every termination_mismatch 0, conds
sha256 == the frozen test file, eval json sha256 == the one status.json lists, episode ids == the test file's ids) and writes
runs/study6/fixed_wall/test/analysis_s6f.json + report_s6f_fragment.md (Traditional Chinese tables).
Per report row (11 rows: 5 single models + 3 two-stage models x 2 evaluation modes), success = outcome == "strict":
  all / near zone (cells 0-2) / far zone (cells 3-9) / 10 cells, pooled k/n and per-seed raw counts; outcome counts; the
  furthest stage reached (0 nothing, 1 grasp, 2 lifted above the wall top, 3 over the wall, 4 in the tray) of the failures;
  evaluation-gate on-rate (on_k / dec_n from status.json) for the lcb05 rows.
Same-seed paired differences (PAIRS; seed k with seed k, n = 5): mean, sd (ddof 1), 95% t(4) interval; descriptive, uncorrected.
Random-wall column: the study 5 opened blind evaluation (runs/study5/phase2_test, results only, conds sha256 pinned in
RANDOM_SHA; cell = id mod 10, which the frozen freeze_s4b3 asserts for every frozen set) for the rows that have a same-mode
counterpart there (RANDOM); the other rows are reported as "none".
A row whose shards are all absent is reported as not run; a row with only some seeds present is an error.

Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/fixed_wall/analyze_s6f.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from collections import Counter  # noqa: E402

sys.path.insert(0, str(HERE))
import make_test_s6f as MT  # noqa: E402

SEEDS = (1, 2, 3, 4, 5)
T4 = 2.7764451051977987  # t quantile 0.975, 4 degrees of freedom
OUT_ROOT = ROOT / "runs/study6/fixed_wall/test"
RANDOM_ROOT = ROOT / "runs/study5/phase2_test"
RANDOM_SHA = "9dbfd8874d6156e70dc122c510b68238526b4ccefd97d78d5f06811bb2f490e2"  # study 5 opened blind set, pinned there
# row -> (shard prefix, "tag" | "mode", tag or mode_dir, plain-words label)
ROWS = {
    "base": ("A", "tag", "sft0", "原始模型（凍結 SmolVLA，0 步）"),
    "A900": ("A900", "tag", "p900k", "共同訓練 90 萬步（校準對象）"),
    "A600": ("A", "tag", "p600k", "共同訓練 60 萬步"),
    "E600": ("E", "tag", "p600k", "純殘差 60 萬步（沒有 DSRL 雜訊）"),
    "B600": ("B600", "tag", "p600k", "兩階段，第二階段 60 萬步"),
    "C_on": ("CD", "mode", "C_stoch_always_on", "兩階段無閘門 30 萬步，殘差常開"),
    "C_lcb": ("CD", "mode", "C_stoch_lcb05", "兩階段無閘門 30 萬步 + 評估時保守閘門"),
    "D_on": ("D", "mode", "stoch_always_on", "兩階段訓練寬鬆閘門 30 萬步，殘差常開"),
    "D_lcb": ("D", "mode", "stoch_lcb05", "兩階段訓練寬鬆閘門 30 萬步 + 評估時保守閘門"),
    "Dl_on": ("CD", "mode", "Dlcb05_stoch_always_on", "兩階段訓練保守閘門 30 萬步，殘差常開"),
    "Dl_lcb": ("CD", "mode", "Dlcb05_stoch_lcb05", "兩階段訓練保守閘門 30 萬步 + 評估時保守閘門"),
}
PAIRS = {  # name -> (row a, row b, plain words); difference = a - b
    "C_evalgate": ("C_lcb", "C_on", "無閘門模型：評估時保守閘門 減 常開"),
    "D_evalgate": ("D_lcb", "D_on", "訓練寬鬆閘門模型：評估時保守閘門 減 常開"),
    "Dl_evalgate": ("Dl_lcb", "Dl_on", "訓練保守閘門模型：評估時保守閘門 減 常開"),
    "train_cons_vs_loose": ("Dl_on", "D_on", "訓練保守閘門 減 訓練寬鬆閘門（兩者都常開）"),
    "evalgate_vs_traingate": ("C_lcb", "Dl_on", "無閘門模型加評估閘門 減 訓練保守閘門模型常開"),
}
# fixed-wall row -> study 5 opened blind evaluation (same checkpoint, same actor mode, same gate mode)
RANDOM = {
    "base": ("part1/S1_s{k}", "tag", "sft0"),
    "A600": ("part1/A_s{k}", "tag", "p600k"),
    "E600": ("part1/E_s{k}", "tag", "p600k"),
    "B600": ("part1/B600_s{k}", "tag", "p600k"),
    "D_on": ("part2/D_s{k}", "mode", "stoch_always_on"),
    "D_lcb": ("part2/D_s{k}", "mode", "stoch_D_lcb05"),
}


# ---------------- pure statistics ----------------

def paired(a: list, b: list) -> dict:
    """Same-seed differences a_k - b_k (rates): mean, sd (ddof 1) and 95% t(4) interval (n must be 5)."""
    assert len(a) == len(b) == 5
    d = [x - y for x, y in zip(a, b)]
    m = sum(d) / 5
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / 4)
    h = T4 * sd / math.sqrt(5)
    return {"per_seed": d, "mean": m, "sd": sd, "ci95": [m - h, m + h], "df": 4, "label": "descriptive, uncorrected"}


def tally(per_seed: dict) -> dict:
    """per_seed {k: [(cell, strict?)]} -> pooled and per-seed k/n for all, zones and cells."""
    def kn(rows, pred):
        sel = [ok for c, ok in rows if pred(c)]
        return [sum(sel), len(sel)]
    preds = {"all": lambda c: True, "near": lambda c: c < 3, "far": lambda c: c >= 3,
             **{f"cell{i}": (lambda c, i=i: c == i) for i in range(10)}}
    seeds = {f"s{k}": {n: kn(r, p) for n, p in preds.items()} for k, r in per_seed.items()}
    pooled = {n: [sum(s[n][0] for s in seeds.values()), sum(s[n][1] for s in seeds.values())] for n in preds}
    return {"pooled": pooled, "per_seed": seeds, "seed_rate_all": [s["all"][0] / s["all"][1] for s in seeds.values()]}


def failures(eps: list) -> dict:
    """Outcome counts and, among non-strict episodes, the furthest stage reached."""
    return {"outcome": dict(Counter(e["outcome"] for e in eps)),
            "fail_max_stage": dict(Counter(str(max(s for _, s in e["stages"])) for e in eps if e["outcome"] != "strict"))}


# ---------------- reading ----------------

def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_entry(sdir: Path, kind: str, key: str, csha: str, ids: list | None) -> tuple[list, dict]:
    """Episodes of one evaluation (tag) or one mode (mode_dir) of a complete shard, sha256-checked."""
    st = json.loads((sdir / "status.json").read_text())
    ents = st.get("evaluations", []) + st.get("modes", [])
    assert st.get("stopped") == "complete" and st.get("termination_mismatch", 0) == 0, f"{sdir}: not complete"
    assert all(e["termination_mismatch"] == 0 for e in ents) and st["conds"]["sha256"] == csha, f"{sdir}: mismatch/conds"
    assert st.get("enable_enhanced_determinism") is False and not st.get("smoke"), f"{sdir}: wrong mode"
    (e,) = [e for e in ents if e.get("tag" if kind == "tag" else "mode_dir") == key]
    (rel,) = [r for r in e["files"] if "/eval/eval_" in f"/{r}"]
    assert sha256_file(sdir / rel) == e["files"][rel], f"{sdir / rel}: sha256 changed"
    eps = json.loads((sdir / rel).read_text())["episodes"]
    if ids is not None:
        assert [int(x["cond"]) for x in eps] == ids, f"{sdir}: episode ids differ from the conditions file"
    return eps, {k: e[k] for k in ("on_k", "dec_n") if k in e}


def row_result(dirs: dict, kind: str, key: str, csha: str, ids, cell_of) -> dict | str:
    present = {k: d for k, d in dirs.items() if (d / "status.json").is_file()}
    if not present:
        return "not run"
    assert len(present) == len(dirs), f"only seeds {sorted(present)} present for {key}"
    per_seed, all_eps, gate = {}, [], {}
    for k, d in dirs.items():
        eps, g = read_entry(d, kind, key, csha, ids)
        per_seed[k] = [(cell_of(int(x["cond"])), x["outcome"] == "strict") for x in eps]
        all_eps += eps
        if g:
            gate[f"s{k}"] = g
    out = {**tally(per_seed), **failures(all_eps)}
    if gate:
        out["gate_on"] = {"per_seed": gate, "pooled": [sum(g["on_k"] for g in gate.values()), sum(g["dec_n"] for g in gate.values())]}
    return out


def analyze(mm: int, out_root: Path = OUT_ROOT, random_root: Path = RANDOM_ROOT, cond_dir: Path = MT.COND_DIR) -> dict:
    conds, cpath, csha = MT.load_test(mm, cond_dir)
    ids = [int(c["id"]) for c in conds]
    cell = {int(c["id"]): int(c["cell"]) for c in conds}
    hd = out_root / f"h{mm:03d}"
    rows = {r: row_result({k: hd / f"{pre}_s{k}" for k in SEEDS}, kind, key, csha, ids, cell.__getitem__)
            for r, (pre, kind, key, _) in ROWS.items()}
    pairs = {}
    for n, (a, b, _) in PAIRS.items():
        ok = isinstance(rows[a], dict) and isinstance(rows[b], dict)
        pairs[n] = paired(rows[a]["seed_rate_all"], rows[b]["seed_rate_all"]) if ok else "not available (row not run)"
    rnd = {r: row_result({k: random_root / RANDOM[r][0].format(k=k) for k in SEEDS}, *RANDOM[r][1:], RANDOM_SHA, None,
                         lambda i: i % 10) if r in RANDOM else "none" for r in ROWS}
    return {"what": "S6 fixed-wall test analysis (DESIGN_fixed_wall_stage2_20261210.md section 6); descriptive, uncorrected",
            "wall_height_mm": mm, "conds": {"path": cpath, "sha256": csha, "n": len(conds)},
            "rows": rows, "pairs": pairs, "random_wall_s5": rnd}


# ---------------- report ----------------

def _pct(kn) -> str:
    return f"{100 * kn[0] / kn[1]:.1f}%（{kn[0]}/{kn[1]}）" if kn[1] else "—"


def markdown(a: dict) -> str:
    L = [f"## 等高牆評估（新增評估，牆高 {a['wall_height_mm'] / 10:g} 公分）", "",
         f"題目檔 `{a['conds']['path']}`（sha256 `{a['conds']['sha256']}`），240 題 × 每組 5 個種子。"
         "成功 = 回合結果為嚴格成功（杯子放進托盤且符合嚴格判定）。所有數字都是描述性、未校正。", "",
         "### 1. 每組成功率", "",
         "| 組別 | 全部 | 近區（格 0–2） | 遠區（格 3–9） | 逐種子（成功/240） |", "| :--- | ---: | ---: | ---: | :--- |"]
    for r, (_, _, _, lab) in ROWS.items():
        x = a["rows"][r]
        if isinstance(x, str):
            L.append(f"| {lab} | 未跑 | | | |")
            continue
        p = x["pooled"]
        L.append(f"| {lab} | {_pct(p['all'])} | {_pct(p['near'])} | {_pct(p['far'])} | "
                 + " ".join(f"{v['all'][0]}" for v in x["per_seed"].values()) + " |")
    L += ["", "### 2. 10 格成功率（5 個種子合併）", "",
          "| 組別 | " + " | ".join(f"格 {i}" for i in range(10)) + " |", "| :--- |" + " ---: |" * 10]
    for r, (_, _, _, lab) in ROWS.items():
        x = a["rows"][r]
        if isinstance(x, dict):
            L.append(f"| {lab} | " + " | ".join(f"{100 * k / n:.0f}" for k, n in (x["pooled"][f"cell{i}"] for i in range(10))) + " |")
    L += ["", "### 3. 失敗類型", "",
          "回合結果：`strict` 嚴格成功、`timeout` 時間到、`fall` 杯子掉落。失敗回合最遠到的階段："
          "0 沒夾到、1 夾到但沒抬過牆頂、2 抬過牆頂但沒越過牆、3 越過牆但沒放進托盤、4 進托盤但不符合嚴格判定。", "",
          "| 組別 | 回合結果 | 失敗回合最遠階段 0/1/2/3/4 | 評估閘門放行比例 |", "| :--- | :--- | :--- | ---: |"]
    for r, (_, _, _, lab) in ROWS.items():
        x = a["rows"][r]
        if isinstance(x, dict):
            st = "/".join(str(x["fail_max_stage"].get(str(i), 0)) for i in range(5))
            g = _pct(x["gate_on"]["pooled"]) if "gate_on" in x else "—"
            L.append(f"| {lab} | {', '.join(f'{k} {v}' for k, v in sorted(x['outcome'].items()))} | {st} | {g} |")
    L += ["", "### 4. 同種子配對差（百分點；95% 區間用 t 分布、自由度 4；描述性、未校正）", "",
          "| 比較 | 平均差 | 95% 區間 | 逐種子差 |", "| :--- | ---: | :--- | :--- |"]
    for n, (_, _, lab) in PAIRS.items():
        p = a["pairs"][n]
        if isinstance(p, str):
            L.append(f"| {lab} | 無法計算（有一組未跑） | | |")
        else:
            L.append(f"| {lab} | {100 * p['mean']:+.1f} | [{100 * p['ci95'][0]:+.1f}, {100 * p['ci95'][1]:+.1f}] | "
                     + " ".join(f"{100 * v:+.1f}" for v in p["per_seed"]) + " |")
    L += ["", "### 5. 隨機牆與等高牆並列（同一存檔、同一種評估方式）", "",
          "隨機牆 = 研究五已開箱的盲測（牆高 4–14 cm 隨機）。兩者測的不是同一件事（等高牆在訓練沒看過的高度，是外推），"
          "不可合併成一個數字。「無」表示研究五沒有用同一種方式評估過這個存檔。", "",
          "| 組別 | 隨機牆 全部 | 等高牆 全部 | 隨機牆 遠區 | 等高牆 遠區 |", "| :--- | ---: | ---: | ---: | ---: |"]
    for r, (_, _, _, lab) in ROWS.items():
        x, y = a["random_wall_s5"][r], a["rows"][r]
        f = lambda z, k: _pct(z["pooled"][k]) if isinstance(z, dict) else ("無" if z == "none" else "未跑")  # noqa: E731
        L.append(f"| {lab} | {f(x, 'all')} | {f(y, 'all')} | {f(x, 'far')} | {f(y, 'far')} |")
    return "\n".join(L) + "\n"


def main(out_root: Path = OUT_ROOT, random_root: Path = RANDOM_ROOT, cond_dir: Path = MT.COND_DIR, h_star_path=None):
    a = analyze(MT.h_star(h_star_path), out_root, random_root, cond_dir)
    (out_root / "analysis_s6f.json").write_text(json.dumps(a, indent=1) + "\n")
    (out_root / "report_s6f_fragment.md").write_text(markdown(a))
    print(f"analyze_s6f: h={a['wall_height_mm']}mm rows_run={sum(isinstance(v, dict) for v in a['rows'].values())}/{len(ROWS)} "
          f"-> {out_root / 'analysis_s6f.json'}, {out_root / 'report_s6f_fragment.md'}")


if __name__ == "__main__":
    main()
