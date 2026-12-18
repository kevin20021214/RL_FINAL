"""Study 6 far-cup training on 10 cm walls: analysis (CPU; DESIGN_rlood_cup_h10_20261218.md section 5). Descriptive,
uncorrected. Unit = one model; its rate in a zone = strict successes / (items of the zone x 2 repeats); zones near ("inner",
cells 0-2, 120 items), far ("outer", cells 3-9, 120 items) and all 240.
Reads every shard of eval_s6rq.plan() under runs/study6/rlood_cup_h10/eval/ with analyze_s6rc.check_model_shard /
check_base_shard (status complete, every termination_mismatch 0, items sha256 == make_items_s6rq's index, smoke false, eval
json / dec_log sha256 == status.json, episode ids == the item file's, model / block / rep / env seed, checkpoint == the pin,
the group's modes, on / decision counts, always_on and res_off open on every decision, native rows recounted). In memory:
eval_s6rq.install(); analyze_s6wg.check_native is called with arm "F" for AFq shards (analyze_s6rc passes "L"), restored after.
Reading rules (design section 5, written before any run; verdicts on the near items only, by analyze_s6rc.paired_rule /
welch_rule):
  per arm g in Aq, ALq, AFq: 1a g always_on - base (one-sample t, 4 df; 有差別), 1b g always_on - res_off (paired; 有效果),
  2a g native - always_on (ALq, AFq), 2b g lcb05 - always_on; 3a ALq - Aq always_on, 3b AFq - Aq always_on (Welch; 有差別).
Numbers only: the same on far and all 240; per mode and zone the per-model rates with mean, sample std, population std; other
modes - always_on; groups - base; per cell; residual-on share at evaluation by zone; training residual-on share after the
bootstrap phase (logs/train_gate.jsonl, phase != "bootstrap"; Aq 100% by recipe); models below 5% of 240 always on.
Writes runs/study6/rlood_cup_h10/analysis_s6rq.json and report_s6rq_fragment.md (Traditional Chinese). Exit 2 (nothing
written) while a shard is missing. --smoke: structure of the smoke shards (runs/study6/rlood_cup_h10/eval_smoke/) only.
Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/rlood_cup_h10/analyze_s6rq.py [--smoke]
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

sys.path.insert(0, str(HERE))
import eval_s6rq as EQ  # noqa: E402
import analyze_s6rc as AR  # noqa: E402  (results/study6/rlood_cup, on sys.path via eval_s6rq)

E, AW, AN, AH, SJ, MQ = EQ.E, AR.AW, AR.AN, AR.AH, EQ.SJ, EQ.MQ
GROUPS = tuple(EQ.NEW_GROUPS)
SEEDS, BASE_K = EQ.SEEDS, EQ.BASE_K
ZONES = ("inner", "outer", "all")
NEW_ROOT, SMOKE_ROOT = ROOT / EQ.OUT_REL[False], ROOT / EQ.OUT_REL[True]
TRAIN_ROOT = ROOT / "runs/study6/rlood_cup_h10/train"
OUT_ROOT = ROOT / "runs/study6/rlood_cup_h10"
FAIL_RATE = 0.05
G_LABEL = {"Aq": "Aq（漸進規則，殘差 10 萬步後常開）", "ALq": "ALq（隊友 DCP-LCB 0.5 訓練閘門）",
           "AFq": "AFq（隊友 QADV-floor 訓練閘門）", "base": "原始 VLA（雜訊 0、殘差 0）"}
Z_LABEL = {"inner": "近杯（格 0–2，RL 訓練沒看過）", "outer": "遠杯（格 3–9，RL 訓練範圍內）", "all": "全部 240 題"}
M_LABEL = AR.M_LABEL
RULE_LABEL = {"1a": "{g} 殘差常開 − 原始 VLA（單樣本 t，df 4）", "1b": "{g} 殘差常開 − {g} 殘差關掉（配對）",
              "2a": "{g} 自己的閘門 − {g} 殘差常開（配對）", "2b": "{g} 評估閘門 lcb05 − {g} 殘差常開（配對）",
              "3a": "ALq − Aq，都殘差常開（Welch）", "3b": "AFq − Aq，都殘差常開（Welch）"}


# ---------------- reading ----------------

def read_shard(sdir: Path, g: str, k: int, r: int, csha: str, ids: list, smoke=False) -> dict:
    """analyze_s6rc.check_model_shard; for AFq the native rows are recounted with arm F."""
    frozen = AW.check_native
    if EQ.NATIVE_ARM[g] == "F":
        def check_native(dl, arm, where):
            assert arm == "L", arm
            return frozen(dl, "F", where)
        AW.check_native = check_native
    try:
        return AR.check_model_shard(sdir, g, k, r, csha, ids, None, smoke)
    finally:
        AW.check_native = frozen


def missing(root: Path = NEW_ROOT) -> list:
    out = []
    for g, k, r in EQ.plan():
        p = root / f"{E.name(g, k)}_r{r}/status.json"
        if not (p.is_file() and json.loads(p.read_text()).get("stopped") == "complete"):
            out.append(f"{E.name(g, k)}_r{r}")
    return out


def read_all(root: Path, csha: str, ids: list) -> dict:
    """{(group, mode, k): [(eps, dec_log) r1, r2]}; base under ("base", "sft0", 1) with dec_log None."""
    data = {}
    for g, k, r in EQ.plan():
        sdir = root / f"{E.name(g, k)}_r{r}"
        if g == "base":
            data.setdefault(("base", "sft0", BASE_K), []).append((AR.check_base_shard(sdir, r, csha, ids), None))
            continue
        for m, pair in read_shard(sdir, g, k, r, csha, ids).items():
            data.setdefault((g, m, k), []).append(pair)
    return data


# ---------------- numbers ----------------

def zone_rate(pairs: list, zone_of: dict, z: str) -> float:
    eps = [x for e, _ in pairs for x in e if z == "all" or zone_of[int(x["cond"])] == z]
    return sum(x["outcome"] == "strict" for x in eps) / len(eps)


def zone_counts(pairs: list, zone_of: dict, z: str) -> list:
    return [sum(x["outcome"] == "strict" for x in e if z == "all" or zone_of[int(x["cond"])] == z) for e, _ in pairs]


def spread(xs: list) -> dict:
    n, m = len(xs), sum(xs) / len(xs)
    ss = sum((x - m) ** 2 for x in xs)
    return {"rates": xs, "mean": m, "sd_sample": math.sqrt(ss / (n - 1)), "sd_population": math.sqrt(ss / n)}


def on_share(run: Path) -> list:
    """[on, n] over the training decisions whose phase != "bootstrap" (logs/train_gate.jsonl)."""
    rows = [json.loads(x) for x in (run / "logs/train_gate.jsonl").read_text().splitlines() if x.strip()]
    post = [r for r in rows if r["phase"] != "bootstrap"]
    assert post, f"{run}: no rows after the bootstrap phase"
    return [sum(sum(r["on"]) for r in post), sum(len(r["on"]) for r in post)]


def analyze(root: Path = NEW_ROOT, train_root: Path = TRAIN_ROOT, pins: Path | None = None) -> dict:
    EQ.install(pins)
    conds, cpath, csha = MQ.load_items()
    ids = [int(c["id"]) for c in conds]
    zone_of = {int(c["id"]): c["zone"] for c in conds}
    cell_of = {int(c["id"]): int(c["cell"]) for c in conds}
    data = read_all(root, csha, ids)
    R = lambda g, m, z: [zone_rate(data[g, m, k], zone_of, z) for k in SEEDS]  # noqa: E731
    base = {z: zone_rate(data["base", "sft0", BASE_K], zone_of, z) for z in ZONES}
    modes = {g: list(E.GROUPS[g]["modes"]) for g in GROUPS}
    cells = {}
    for g in (*GROUPS, "base"):
        for m in (["sft0"] if g == "base" else modes[g]):
            ks = (BASE_K,) if g == "base" else SEEDS
            v = {z: {"counts": [zone_counts(data[g, m, k], zone_of, z) for k in ks]} for z in ZONES}
            if g != "base":
                for z in ZONES:
                    v[z].update(spread(R(g, m, z)))
            allep = [x for k in ks for eps, _ in data[g, m, k] for x in eps]
            v["per_cell"] = [[sum(x["outcome"] == "strict" for x in allep if cell_of[int(x["cond"])] == i),
                              sum(cell_of[int(x["cond"])] == i for x in allep)] for i in range(MQ.MI.N_CELLS)]
            if m in ("lcb05", "native"):
                v["open_by_zone"] = AR.open_by_zone([p for k in ks for p in data[g, m, k]], zone_of)
            cells[f"{g}/{m}"] = v
    rules, extra = {}, {}
    for z in ZONES:
        r = {}
        for g in GROUPS:
            on = R(g, "always_on", z)
            r[f"1a_{g}"] = AR.paired_rule(on, [base[z]] * 5, True)
            r[f"1b_{g}"] = AR.paired_rule(on, R(g, "res_off", z), False)
            if "native" in modes[g]:
                r[f"2a_{g}"] = AR.paired_rule(R(g, "native", z), on, False)
            r[f"2b_{g}"] = AR.paired_rule(R(g, "lcb05", z), on, False)
        r["3a_ALq_minus_Aq"] = AR.welch_rule(R("ALq", "always_on", z), R("Aq", "always_on", z))
        r["3b_AFq_minus_Aq"] = AR.welch_rule(R("AFq", "always_on", z), R("Aq", "always_on", z))
        if z != "inner":
            for x in r.values():
                x["verdict"] = None  # numbers only
        rules[z] = r
        e = {}
        for g in GROUPS:
            e[f"{g}/always_on_minus_base"] = AN.paired(R(g, "always_on", z), [base[z]] * 5)
            for m in modes[g]:
                if m != "always_on":
                    e[f"{g}/{m}_minus_always_on"] = AN.paired(R(g, m, z), R(g, "always_on", z))
        extra[z] = e
    train = {"Aq": {"note": "residual always on after the bootstrap phase by recipe (no training gate)",
                    "share": {k: 1.0 for k in SEEDS}}}
    for g in ("ALq", "AFq"):
        sh = {k: on_share(train_root / E.name(g, k)) for k in SEEDS}
        train[g] = {"on_n": sh, "share": {k: v[0] / v[1] for k, v in sh.items()},
                    "spread": spread([v[0] / v[1] for v in sh.values()])}
    below = {g: [k for k in SEEDS if zone_rate(data[g, "always_on", k], zone_of, "all") < FAIL_RATE] for g in GROUPS}
    return {"what": "S6 far-cup training on 10 cm walls, 10 cm evaluation, analysis (DESIGN_rlood_cup_h10_20261218.md "
                    "section 5); descriptive, uncorrected",
            "conds": {"path": cpath, "sha256": csha, "n": len(ids),
                      "per_zone": {z: sum(v == z for v in zone_of.values()) for z in ZONES[:2]}},
            "base_rate": base, "cells": cells, "rules": rules, "numbers_only": extra, "train_on_share": train,
            "below_5pct_always_on": below}


# ---------------- report ----------------

_pp, _ci = AW._pp, AW._ci


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _kn(c: list, n: int) -> str:
    s, t = sum(map(sum, c)), n * sum(len(x) for x in c)
    return f"{100 * s / t:.1f}%（{s}/{t}）"


def _row(key: str, p: dict) -> str:
    rid, g = key.split("_")[0], key.split("_")[1]
    label = RULE_LABEL[rid].format(g=g)
    if "per_seed" in p:
        body = f"{_pp(p['mean'])} | {_ci(p['ci95'])} | " + "、".join(_pp(d) for d in p["per_seed"]) + f" | {p['same_sign_models']}/5"
    else:
        body = f"{_pp(p['diff'])} | {_ci(p['ci95'])} | — | —"
    return f"| {rid} {label} | {body} | {p['verdict'] or '只列數字'} |"


def markdown(a: dict) -> str:
    c, nz = a["cells"], a["conds"]["per_zone"]
    n_all = nz["inner"] + nz["outer"]
    L = ["## RL 只練遠杯（牆 10 公分）：考近杯和遠杯（牆 10 公分）", "",
         f"評估題目 `{a['conds']['path']}`（sha256 `{a['conds']['sha256']}`）：近杯 {nz['inner']} 題、遠杯 {nz['outer']} 題，"
         "牆高都是 10 公分。訓練和評估的牆一樣高，RL 沒看過的只有近杯的位置。每個模型 1,000k 的檢查點、確定性動作、"
         "每題跑 2 次。成功 = 嚴格成功。所有數字都是描述性的，沒有做多重比較校正。", "",
         "10 公分在示範資料的牆高範圍（8–10 公分）裡，原始 VLA 在近杯本來就做得不錯、遠杯很差。所以 1a 問的是："
         "「RL 只在遠杯練，會不會把 VLA 原本在近杯的本事弄壞」；2a、2b 問的是閘門能不能把這份本事保住。", "",
         "### 1. 成功率（5 個模型合計，2 次重複）", "", "| 模型 | 模式 | 近杯 | 遠杯 | 全部 |", "| :--- | :--- | ---: | ---: | ---: |"]
    for key, v in c.items():
        g, m = key.split("/")
        L.append(f"| {G_LABEL[g]} | {M_LABEL[m]} | {_kn(v['inner']['counts'], nz['inner'])} | "
                 f"{_kn(v['outer']['counts'], nz['outer'])} | {_kn(v['all']['counts'], n_all)} |")
    L += ["", "### 2. 事先寫好的判讀規則（近杯才下結論；遠杯、全部只列數字）", "",
          "配對 / 單樣本：95% t 區間（自由度 4），區間不含 0 而且 5 個模型裡至少 4 個同號才算。Welch：兩組各 5 個獨立訓練，"
          "95% 區間不含 0 才算。單位是百分點（pp）。", ""]
    for z in ZONES:
        L += [f"#### {Z_LABEL[z]}", "", "| 比較 | 平均差 (pp) | 95% 區間 | 各模型 | 同號 | 判讀 |", "| :--- | ---: | :--- | :--- | ---: | :--- |"]
        L += [_row(k, p) for k, p in a["rules"][z].items()]
        L.append("")
    L += ["原始 VLA 合併成功率：" + "、".join(f"{Z_LABEL[z][:2]} {_pct(a['base_rate'][z])}" for z in ZONES)
          + "（2 次重複；1a 把它當成固定值）。", "",
          "### 3. 各模型成功率（只列數字）", "", "| 模型 / 模式 | 區域 | 各模型 | 平均 | 樣本標準差 | 母體標準差 |",
          "| :--- | :--- | :--- | ---: | ---: | ---: |"]
    for key, v in c.items():
        if key.startswith("base/"):
            continue
        for z in ZONES:
            s = v[z]
            L.append(f"| {key} | {Z_LABEL[z][:2]} | " + "、".join(_pct(x) for x in s["rates"])
                     + f" | {_pct(s['mean'])} | {100 * s['sd_sample']:.1f} | {100 * s['sd_population']:.1f} |")
    L += ["", "### 4. 其他差（只列數字）", "", "| 區域 | 比較 | 差 (pp) | 95% 區間 |", "| :--- | :--- | ---: | :--- |"]
    for z in ZONES:
        for k, p in a["numbers_only"][z].items():
            L.append(f"| {Z_LABEL[z][:2]} | {k} | {_pp(p['mean'])} | {_ci(p['ci95'])} |")
    L += ["", "### 5. 每一格（合計）", "", "| 模型 / 模式 | " + " | ".join(f"格 {i}" for i in range(MQ.MI.N_CELLS)) + " |",
          "| :--- |" + " ---: |" * MQ.MI.N_CELLS]
    L += [f"| {key} | " + " | ".join(f"{s}/{n}" for s, n in v["per_cell"]) + " |" for key, v in c.items()]
    L += ["", "### 6. 殘差真的有開的比例", "", "評估時（episode 還在跑的決策）：", "", "| 模型 / 模式 | 近杯 | 遠杯 |", "| :--- | ---: | ---: |"]
    for key, v in c.items():
        if "open_by_zone" in v:
            o = v["open_by_zone"]
            L.append(f"| {key} | " + " | ".join(f"{_pct(o[z][0] / o[z][1])}（{o[z][0]}/{o[z][1]}）" if o[z][1] else "—"
                                                 for z in ("inner", "outer")) + " |")
    t = a["train_on_share"]
    L += ["", "訓練時（bootstrap 之後的決策）：Aq 照設計是 100%；"
          + "；".join(f"{g} " + "、".join(f"模型 {k} {_pct(x)}" for k, x in t[g]["share"].items())
                     + f"（平均 {_pct(t[g]['spread']['mean'])} ± {100 * t[g]['spread']['sd_sample']:.1f}）" for g in ("ALq", "AFq")) + "。",
          "", "殘差常開時全部 240 題成功率低於 5% 的模型（留在結果裡）："
          + "；".join(f"{g} {len(v)} 個" + (f"（模型 {'、'.join(map(str, v))}）" if v else "") for g, v in a["below_5pct_always_on"].items()) + "。"]
    L += ["", "### 7. 限制", "",
          "- 新題目（種子 47004）沒有給任何模型訓練或挑選用過；但它不是盲測集，這是第一次用。",
          "- 原始 VLA 的基準只有 2 次重複，1a 把它當固定值。",
          "- 每組 5 個訓練；同一組的模型可以差很多。",
          "- critic 讀到模擬器的特權資訊（真實牆的位置和高度）；閘門只是模擬器裡的診斷。",
          "- 基底 SmolVLA 只看過 8–10 公分的牆，沒有重新訓練。"]
    return "\n".join(L) + "\n"


def summary_line(a: dict) -> str:
    r = a["rules"]["inner"]
    return "analyze_s6rq: near items: " + "; ".join(f"{k} {_pp(p.get('mean', p.get('diff')))} pp {p['verdict']}" for k, p in r.items())


def smoke(root: Path = SMOKE_ROOT, pins=None) -> int:
    EQ.install(pins)
    conds, _, csha = SJ.load_conds(True)
    ids = [int(c["id"]) for c in conds]
    parts = []
    for g in ("base", *GROUPS):
        sdir = root / f"{E.name(g, 1)}_r1"
        if not (sdir / "status.json").is_file():
            continue
        if g == "base":
            parts.append(f"base {AR.strict(AR.check_base_shard(sdir, 1, csha, ids, smoke=True))}/{len(ids)}")
            continue
        out = read_shard(sdir, g, 1, 1, csha, ids, smoke=True)
        assert list(out) == list(E.GROUPS[g]["modes"]), f"{sdir}: modes {list(out)}"
        parts.append(f"{g} " + ", ".join(f"{m} {AR.strict(e)}/{len(e)} open {'/'.join(map(str, SJ.gate_counts(d, e)))}"
                                        for m, (e, d) in out.items()))
    assert parts, f"no smoke shard under {root}"
    print("analyze_s6rq --smoke: structure ok; " + "; ".join(parts))
    return 0


def main(argv=None, out_root: Path = OUT_ROOT, **kw):
    ap = argparse.ArgumentParser(description="Study 6 far-cup training on 10 cm walls: analysis.")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.smoke:
        return smoke(kw.get("smoke_root", SMOKE_ROOT), kw.get("pins"))
    miss = missing(kw.get("root", NEW_ROOT))
    if miss:
        print(f"analyze_s6rq: {len(miss)} shards missing or not complete ({', '.join(miss[:6])}{' ...' if len(miss) > 6 else ''}); "
              "nothing written")
        return 2
    res = analyze(**kw)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "analysis_s6rq.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    (out_root / "report_s6rq_fragment.md").write_text(markdown(res))
    print(f"{summary_line(res)} -> {out_root / 'analysis_s6rq.json'}, {out_root / 'report_s6rq_fragment.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
