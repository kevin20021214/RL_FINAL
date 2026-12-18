"""Study 6 RL-unseen cup positions, analysis (CPU; DESIGN_rlood_cup_20261217.md section 5). Descriptive, uncorrected.
Unit = one model; its rate in a zone = strict successes / (items of the zone x 2 repeats): near = cells 0-2 ("inner", 120
items, 240 episodes per model), far = cells 3-9 ("outer", 120 items).
Reads every shard of eval_s6rc.plan() under runs/study6/rlood_cup/eval/: model shards through analyze_s6j.read_mode (status
complete, every termination_mismatch 0, items sha256, smoke false, eval json / dec_log sha256 == status.json, episode ids ==
the item file's) plus status model / block / rep / env_seed, checkpoint == the pin, the group's modes (controls: the full
list or always_on only, the same in all 10 shards), on / decision counts, always_on and res_off open on every decision,
res_off rows named, native rows recounted (analyze_s6wg.check_native, arm L); base shards through analyze_s6f.read_entry
(tag sft0, job base_r<r>, arm A, env seed).
Reading rules (section 5; verdicts on the near items only):
  1a Ao always_on - base: per model rate minus the pooled base rate (2 repeats, 240 episodes), one-sample t, 4 df
     (= analyze_s6f.paired against the constant), interval excludes 0 and >= 4 of 5 same sign -> 有差別（正/負）, else 看不出差別
  1b Ao always_on - Ao res_off: paired, t(4), analyze_s6j.verdict -> 有效果（正/負）| 看不出效果
  2  ALo native - ALo always_on; Ao lcb05 - Ao always_on; ALo lcb05 - ALo always_on: paired, same rule
  3  Ao always_on - A1000h always_on; ALo always_on - AL1000h always_on: Welch 95% (analyze_s6h.welch) -> 有差別 | 看不出差別
  4  the same comparisons on the far items: numbers only
Numbers only: all items; per cell; every other mode minus always_on per group; every group minus base; new minus control for
every mode both have; residual-on share at evaluation by zone (lcb05, native); dev curves by zone (training's own 120 dev
items: 36 near, 84 far); training resets (check_s6rc_train.json); failures; models below 5%.
Writes runs/study6/rlood_cup/analysis_s6rc.json and report_s6rc_fragment.md (Traditional Chinese). Exit 2 (nothing written)
while a shard is missing. --smoke: structure of the smoke shards (runs/study6/rlood_cup/eval_smoke/) only.
Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/rlood_cup/analyze_s6rc.py [--smoke]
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

sys.path.insert(0, str(HERE))
import eval_s6rc as E  # noqa: E402
import analyze_s6wg as AW  # noqa: E402  (results/study6/joint_whengate, on sys.path via eval_s6rc)

AJ, AN, AH, SJ, MI, T = AW.AJ, AW.AN, AW.AH, E.SJ, E.MI, E.T
SEEDS, REPS, GROUPS = E.SEEDS, E.REPS, E.GROUPS
MODEL_GROUPS = ("Ao", "ALo", "A", "AL")
ZONES = ("inner", "outer")
NEW_ROOT, SMOKE_ROOT = ROOT / E.OUT_REL[False], ROOT / E.OUT_REL[True]
OUT_ROOT = ROOT / "runs/study6/rlood_cup"
TRAIN = {"Ao": ROOT / "runs/study6/rlood_cup/train", "ALo": ROOT / "runs/study6/rlood_cup/train",
         "A": ROOT / "runs/study6/highwall_train", "AL": ROOT / "runs/study6/joint_whengate/train"}
CONTROL = {"Ao": "A", "ALo": "AL"}
G_LABEL = {"Ao": "Ao（只練遠杯，殘差常開訓練）", "ALo": "ALo（只練遠杯，隊友 DCP-LCB 0.5 訓練閘門）",
           "A": "A1000h（全範圍杯子，殘差常開訓練）", "AL": "AL1000h（全範圍杯子，DCP-LCB 0.5 訓練閘門）",
           "base": "原始 VLA（雜訊 0、殘差 0）"}
M_LABEL = {"always_on": "殘差常開", "res_off": "殘差關掉", "lcb05": "評估閘門 lcb05", "native": "自己的訓練閘門規則",
           "sft0": "原始 VLA"}
Z_LABEL = {"inner": "近杯（格 0–2，RL 訓練沒看過）", "outer": "遠杯（格 3–9，RL 訓練範圍內）"}
EFFECT_TO_DIFF = {"有效果（正）": "有差別（正）", "有效果（負）": "有差別（負）", "看不出效果": "看不出差別"}


def strict(eps: list) -> int:
    return sum(x["outcome"] == "strict" for x in eps)


# ---------------- reading ----------------

def _files_ok(sdir: Path, files: dict) -> None:
    for rel, h in files.items():
        assert AN.sha256_file(sdir / rel) == h, f"{sdir / rel}: sha256 changed"


def check_model_shard(sdir: Path, group: str, k: int, r: int, csha: str, ids: list, new_pins=None, smoke=False) -> dict:
    """{mode: (eps, dec_log)} of one model shard, checked (module docstring)."""
    st = json.loads((sdir / "status.json").read_text())
    assert (st["model"], st["block"], st["rep"], st["env_seed"]) == (f"A900_s{k}", "det", r, E.env_seed(group, k, r)), sdir
    assert st["checkpoint"] == E.pin(group, k, new_pins), f"{sdir}: checkpoint != the {E.name(group, k)} pin"
    ms = [e["mode_dir"] for e in st["modes"]]
    assert ms == list(GROUPS[group]["modes"]) or (GROUPS[group]["control"] and ms == list(E.ON_ONLY)), f"{sdir}: modes {ms}"
    if smoke:
        assert st["stopped"] == "complete" and st["termination_mismatch"] == 0 and st["smoke"] is True, sdir
        assert st["conds"]["sha256"] == csha and st["enable_enhanced_determinism"] is False, sdir
        out = {}
        for e in st["modes"]:
            assert e["termination_mismatch"] == 0, sdir
            _files_ok(sdir, e["files"])
            (rel,) = [x for x in e["files"] if "/eval/eval_" in f"/{x}"]
            eps = json.loads((sdir / rel).read_text())["episodes"]
            assert [int(x["cond"]) for x in eps] == ids, f"{sdir}: episode ids"
            out[e["mode_dir"]] = (eps, json.loads((sdir / e["mode_dir"] / "dec_log.json").read_text()))
    else:
        out = {m: AJ.read_mode(sdir, m, csha, ids) for m in ms}
    for e in st["modes"]:
        m = e["mode_dir"]
        eps, dl = out[m]
        on_k, dec_n = SJ.gate_counts(dl, eps)
        assert (on_k, dec_n) == (e["on_k"], e["dec_n"]) and dec_n > 0, f"{sdir}: {m} on / decision counts"
        assert all(x["mode"] == m for x in dl), f"{sdir}: {m} dec_log mode"
        if m in ("always_on", "res_off"):
            assert on_k == dec_n, f"{sdir}: {m} not open on every decision"
        if m == "lcb05":
            assert all("a_mean" in x and "a_std" in x for x in dl), sdir
    if "native" in out:
        AW.check_native(out["native"][1], "L", sdir)
    return out


def check_base_shard(sdir: Path, r: int, csha: str, ids: list, smoke=False) -> list:
    st = json.loads((sdir / "status.json").read_text())
    assert (st["job_id"], st["arm"], st["seed"], st["env_seed"]) == (f"base_r{r}", "A", E.BASE_K, E.env_seed("base", 1, r)), sdir
    (e,) = st["evaluations"]
    assert e["tag"] == "sft0" and e["ckpt_rel"] is None and e["env_steps"] == 0, sdir
    if not smoke:
        return AN.read_entry(sdir, "tag", "sft0", csha, ids)[0]
    assert st["stopped"] == "complete" and st["termination_mismatch"] == 0 and st["smoke"] is True, sdir
    assert st["conds"]["sha256"] == csha and e["termination_mismatch"] == 0, sdir
    _files_ok(sdir, e["files"])
    (rel,) = [x for x in e["files"] if "/eval/eval_" in f"/{x}"]
    eps = json.loads((sdir / rel).read_text())["episodes"]
    assert [int(x["cond"]) for x in eps] == ids, f"{sdir}: episode ids"
    return eps


def missing(root: Path = NEW_ROOT) -> list:
    out = []
    for g, k, r in E.plan():
        p = root / f"{E.name(g, k)}_r{r}/status.json"
        if not (p.is_file() and json.loads(p.read_text()).get("stopped") == "complete"):
            out.append(f"{E.name(g, k)}_r{r}")
    return out


def read_all(root: Path, csha: str, ids: list, new_pins=None) -> dict:
    """{(group, mode, k): [(eps, dec_log) r1, r2]}; base under ("base", "sft0", 1) with dec_log None."""
    data = {}
    for g, k, r in E.plan():
        sdir = root / f"{E.name(g, k)}_r{r}"
        if g == "base":
            data.setdefault(("base", "sft0", E.BASE_K), []).append((check_base_shard(sdir, r, csha, ids), None))
            continue
        for m, pair in check_model_shard(sdir, g, k, r, csha, ids, new_pins).items():
            data.setdefault((g, m, k), []).append(pair)
    for g in MODEL_GROUPS:
        ms = {tuple(m for m in GROUPS[g]["modes"] if (g, m, k) in data) for k in SEEDS}
        assert len(ms) == 1, f"group {g}: different modes across models"
    return data


# ---------------- numbers ----------------

def counts(data: dict, g: str, m: str, zone_of: dict, zone: str | None) -> list:
    """[[r1, r2] strict count of the zone's items] per model (base: one model)."""
    ks = (E.BASE_K,) if g == "base" else SEEDS
    return [[sum(x["outcome"] == "strict" for x in eps if zone is None or zone_of[int(x["cond"])] == zone)
             for eps, _ in data[g, m, k]] for k in ks]


def rates(c: list, n: int) -> list:
    return [sum(x) / (n * len(x)) for x in c]


def modes_of(data: dict, g: str) -> list:
    return [m for m in GROUPS[g]["modes"] if (g, m, SEEDS[0]) in data]


def paired_rule(a: list, b: list, diff_words: bool) -> dict:
    p = AN.paired(a, b)
    v, same = AJ.verdict(p)
    return {**p, "verdict": EFFECT_TO_DIFF[v] if diff_words else v, "same_sign_models": same}


def welch_rule(a: list, b: list) -> dict:
    w = AH.welch(a, b)
    return {**w, "verdict": AW.welch_verdict(w)}


def open_by_zone(pairs: list, zone_of: dict) -> dict:
    """Residual-on share at evaluation over decisions while the episode runs (16 m < length), by zone: {zone: [on, n]}."""
    out = {z: [0, 0] for z in ZONES}
    for eps, dl in pairs:
        by_batch = {}
        for x in dl:
            by_batch.setdefault(x["batch"], []).append(x)
        for j, ep in enumerate(eps):
            bi, jj = divmod(j, T.N_ENV)
            c = out[zone_of[int(ep["cond"])]]
            for x in by_batch.get(bi, []):
                if 16 * x["m"] < int(ep["length"]):
                    c[0] += int(bool(x["on"][jj]))
                    c[1] += 1
    return out


def dev_by_zone(root: Path, prefix: str, dev_zone: list) -> dict:
    """{eval_point: {zone: [strict count per model]}} from logs/eval.jsonl of <root>/<prefix>_s1..5 (5 models present)."""
    out = {}
    for k in SEEDS:
        p = root / f"{prefix}_s{k}/logs/eval.jsonl"
        if not p.is_file():
            return {}
        for line in p.read_text().splitlines():
            x = json.loads(line)
            o = x["per_condition_outcome"]
            assert len(o) == len(dev_zone), p
            d = out.setdefault(str(x["eval_point"]), {z: [] for z in ZONES})
            for z in ZONES:
                d[z].append(sum(v == "strict" for v, zz in zip(o, dev_zone) if zz == z))
    return {p: v for p, v in sorted(out.items(), key=lambda kv: int(kv[0])) if len(v["inner"]) == 5}


def train_resets(root: Path) -> dict:
    out = {}
    for g in ("Ao", "ALo"):
        for k in SEEDS:
            p = root / f"{E.name(g, k)}/check_s6rc_train.json"
            if p.is_file():
                rd = json.loads(p.read_text())["reset_distribution"]
                out[E.name(g, k)] = {x: rd[x] for x in ("n", "inner", "bridge", "outer", "out_of_range", "cup_x_ks", "ks_limit")}
    return out


def analyze(root: Path = NEW_ROOT, new_pins=None, train: dict = TRAIN) -> dict:
    conds, cpath, csha = MI.load_items()
    ids = [int(c["id"]) for c in conds]
    zone_of = {int(c["id"]): c["zone"] for c in conds}
    cell_of = {int(c["id"]): int(c["cell"]) for c in conds}
    n_zone = {z: sum(v == z for v in zone_of.values()) for z in ZONES}
    data = read_all(root, csha, ids, new_pins)
    cells = {}
    for g in (*MODEL_GROUPS, "base"):
        for m in (("sft0",) if g == "base" else modes_of(data, g)):
            key = f"{g}/{m}"
            cells[key] = {"all": counts(data, g, m, zone_of, None)}
            for z in ZONES:
                c = counts(data, g, m, zone_of, z)
                cells[key][z] = {"counts": c, "model_rate": rates(c, n_zone[z])}
            ks = (E.BASE_K,) if g == "base" else SEEDS
            allep = [x for k in ks for eps, _ in data[g, m, k] for x in eps]
            cells[key]["per_cell"] = [[sum(x["outcome"] == "strict" for x in allep if cell_of[int(x["cond"])] == i),
                                       sum(cell_of[int(x["cond"])] == i for x in allep)] for i in range(MI.N_CELLS)]
            cells[key]["failures"] = {z: AN.failures([x for x in allep if zone_of[int(x["cond"])] == z]) for z in ZONES}
            if m in ("lcb05", "native"):
                cells[key]["open_by_zone"] = open_by_zone([p for k in ks for p in data[g, m, k]], zone_of)
    rate = lambda key, z: cells[key][z]["model_rate"]  # noqa: E731
    base = {z: rate("base/sft0", z)[0] for z in ZONES}
    rules = {}
    for z in ZONES:
        verdict = z == "inner"
        r = {"1a_Ao_on_minus_base": paired_rule(rate("Ao/always_on", z), [base[z]] * 5, True),
             "1b_Ao_on_minus_Ao_resoff": paired_rule(rate("Ao/always_on", z), rate("Ao/res_off", z), False),
             "2a_ALo_native_minus_on": paired_rule(rate("ALo/native", z), rate("ALo/always_on", z), False),
             "2b_Ao_lcb05_minus_on": paired_rule(rate("Ao/lcb05", z), rate("Ao/always_on", z), False),
             "2c_ALo_lcb05_minus_on": paired_rule(rate("ALo/lcb05", z), rate("ALo/always_on", z), False),
             "3a_Ao_on_minus_A1000h_on": welch_rule(rate("Ao/always_on", z), rate("A/always_on", z)),
             "3b_ALo_on_minus_AL1000h_on": welch_rule(rate("ALo/always_on", z), rate("AL/always_on", z))}
        if not verdict:
            for x in r.values():
                x["verdict"] = None  # rule 4: numbers only
        rules[z] = r
    extra = {}
    for z in ZONES:
        e = {}
        for g in MODEL_GROUPS:
            e[f"{g}/always_on_minus_base"] = AN.paired(rate(f"{g}/always_on", z), [base[z]] * 5)
            for m in modes_of(data, g):
                if m != "always_on":
                    e[f"{g}/{m}_minus_always_on"] = AN.paired(rate(f"{g}/{m}", z), rate(f"{g}/always_on", z))
        for g, c in CONTROL.items():
            for m in modes_of(data, g):
                if m in modes_of(data, c):
                    e[f"{g}_minus_{c}/{m}"] = AH.welch(rate(f"{g}/{m}", z), rate(f"{c}/{m}", z))
        e["models_below_5pct"] = {key: [k for k, x in zip(SEEDS, v[z]["model_rate"]) if x < 0.05]
                                  for key, v in cells.items() if not key.startswith("base/")}
        extra[z] = e
    dev = T.load_conditions("dev", False)[0]
    dev_zone = [c["zone"] for c in dev]
    prefix = {g: GROUPS[g]["prefix"] for g in MODEL_GROUPS}
    return {"what": "S6 RL-unseen cup positions, analysis (DESIGN_rlood_cup_20261217.md section 5); descriptive, uncorrected",
            "conds": {"path": cpath, "sha256": csha, "n": len(ids), "per_zone": n_zone},
            "base_rate": base, "cells": cells, "rules": rules, "numbers_only": extra,
            "dev_by_zone": {g: dev_by_zone(train[g], prefix[g], dev_zone) for g in MODEL_GROUPS},
            "dev_items_per_zone": {z: dev_zone.count(z) for z in ZONES},
            "train_resets": train_resets(train["Ao"])}


# ---------------- report ----------------

_pp, _ci = AW._pp, AW._ci


def _kn(c: list, n: int) -> str:
    s, t = sum(map(sum, c)), n * sum(len(x) for x in c)
    return f"{100 * s / t:.1f}%（{s}/{t}）" if t else "—"


def _rule_row(label: str, p: dict) -> str:
    if "per_seed" in p:
        body = (f"{_pp(p['mean'])} | {_ci(p['ci95'])} | " + "、".join(_pp(d) for d in p["per_seed"])
                + f" | {p['same_sign_models']}/5")
    else:
        body = f"{_pp(p['diff'])} | {_ci(p['ci95'])} | — | —"
    return f"| {label} | {body} | {p['verdict'] or '只列數字'} |"


RULE_LABEL = {"1a_Ao_on_minus_base": "1a Ao 殘差常開 − 原始 VLA（單樣本 t，df 4）",
              "1b_Ao_on_minus_Ao_resoff": "1b Ao 殘差常開 − Ao 殘差關掉（同模型配對）",
              "2a_ALo_native_minus_on": "2a ALo 自己的閘門 − ALo 殘差常開（配對）",
              "2b_Ao_lcb05_minus_on": "2b Ao 評估閘門 lcb05 − Ao 殘差常開（配對）",
              "2c_ALo_lcb05_minus_on": "2c ALo 評估閘門 lcb05 − ALo 殘差常開（配對）",
              "3a_Ao_on_minus_A1000h_on": "3a Ao − A1000h，都殘差常開（Welch）",
              "3b_ALo_on_minus_AL1000h_on": "3b ALo − AL1000h，都殘差常開（Welch）"}


def markdown(a: dict) -> str:
    c, nz = a["cells"], a["conds"]["per_zone"]
    L = ["## RL 只練遠杯：近杯會不會被弄壞？", "",
         f"評估題目 `{a['conds']['path']}`（sha256 `{a['conds']['sha256']}`）：240 題，近杯 {nz['inner']} 題、遠杯 "
         f"{nz['outer']} 題，牆高 4–14 公分。每個模型 1,000k 的檢查點、確定性動作、每題跑 2 次。成功 = 嚴格成功。"
         "所有數字都是描述性的，沒有做多重比較校正。", "",
         "### 1. 成功率（5 個模型合計，2 次重複）", "",
         "| 模型 | 模式 | 近杯 | 遠杯 | 全部 |", "| :--- | :--- | ---: | ---: | ---: |"]
    for key, v in c.items():
        g, m = key.split("/")
        n_all = nz["inner"] + nz["outer"]
        L.append(f"| {G_LABEL[g]} | {M_LABEL[m]} | {_kn(v['inner']['counts'], nz['inner'])} | "
                 f"{_kn(v['outer']['counts'], nz['outer'])} | {_kn(v['all'], n_all)} |")
    L += ["", "### 2. 事先寫好的判讀規則（近杯才下結論；遠杯只列數字）", "",
          "配對 / 單樣本：95% t 區間（自由度 4），區間不含 0 而且 5 個模型裡至少 4 個同號才算。Welch：兩組各 5 個獨立訓練，"
          "95% 區間不含 0 才算。單位是百分點（pp）。", ""]
    for z in ZONES:
        L += [f"#### {Z_LABEL[z]}", "", "| 比較 | 平均差 (pp) | 95% 區間 | 各模型 | 同號 | 判讀 |",
              "| :--- | ---: | :--- | :--- | ---: | :--- |"]
        L += [_rule_row(RULE_LABEL[k], p) for k, p in a["rules"][z].items()]
        L.append("")
    L += [f"原始 VLA 合併成功率：近杯 {100 * a['base_rate']['inner']:.1f}%、遠杯 {100 * a['base_rate']['outer']:.1f}%"
          "（2 次重複；1a 把它當成固定值，沒有算進它自己的抽樣誤差）。", "",
          "### 3. 只列數字", "", "| 區域 | 比較 | 差 (pp) | 95% 區間 |", "| :--- | :--- | ---: | :--- |"]
    for z in ZONES:
        for k, p in a["numbers_only"][z].items():
            if k != "models_below_5pct":
                d = p["mean"] if "mean" in p else p["diff"]
                L.append(f"| {Z_LABEL[z][:2]} | {k} | {_pp(d)} | {_ci(p['ci95'])} |")
    L += ["", "### 4. 每一格的成功率（合計）", "", "| 模型 / 模式 | " + " | ".join(f"格 {i}" for i in range(MI.N_CELLS)) + " |",
          "| :--- |" + " ---: |" * MI.N_CELLS]
    for key, v in c.items():
        L.append(f"| {key} | " + " | ".join(f"{s}/{n}" for s, n in v["per_cell"]) + " |")
    L += ["", "### 5. 評估時殘差真的有開的比例（episode 還在跑的決策）", "", "| 模型 / 模式 | 近杯 | 遠杯 |",
          "| :--- | ---: | ---: |"]
    for key, v in c.items():
        if "open_by_zone" in v:
            o = v["open_by_zone"]
            L.append(f"| {key} | " + " | ".join(f"{100 * o[z][0] / o[z][1]:.1f}%（{o[z][0]}/{o[z][1]}）" if o[z][1] else "—"
                                                 for z in ZONES) + " |")
    di = a["dev_items_per_zone"]
    L += ["", f"### 6. 訓練中的 dev 曲線（120 題 dev：近杯 {di['inner']}、遠杯 {di['outer']}；殘差常開；5 個模型合計嚴格成功）", "",
          "| 步數 | Ao 近 | A1000h 近 | ALo 近 | AL1000h 近 | Ao 遠 | A1000h 遠 | ALo 遠 | AL1000h 遠 |",
          "| :--- |" + " ---: |" * 8]
    dv = a["dev_by_zone"]
    for p in dv["Ao"] or dv["A"]:
        cell = lambda g, z: str(sum(dv[g][p][z])) if p in dv.get(g, {}) else "—"  # noqa: E731
        L.append(f"| {int(p):,} | " + " | ".join(cell(g, z) for z in ZONES for g in MODEL_GROUPS) + " |")
    L += ["", "### 7. 訓練時杯子位置的檢查（check_s6rc_train.json）", "", "| 模型 | 重置次數 | 近杯 | 過渡帶 | 遠杯 | 超出範圍 |",
          "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    for nm, x in a["train_resets"].items():
        L.append(f"| {nm} | {x['n']} | {x['inner']} | {x['bridge']} | {x['outer']} | {x['out_of_range']} |")
    L += ["", "### 8. 限制", "",
          "- 近杯 / 遠杯的題目是新產生的（種子 47003），沒有給任何模型訓練或挑選用過；但它不是盲測集，報告完就算用過一次。",
          "- 原始 VLA 的基準只有 2 次重複（240 個近杯 episode），1a 把它當固定值，沒有把它的抽樣誤差算進去。",
          "- 每組 5 個訓練；同一個種子在 Ao / A1000h 之間不是配對（訓練資料不同），所以第 3 條用 Welch。",
          "- A1000h / AL1000h 是 12/12、12/15–16 訓練好的舊模型，只在這批新題目上重新評估。",
          "- critic 讀到模擬器的特權資訊（真實牆的位置和高度）；閘門只是模擬器裡的診斷。",
          "- 基底 SmolVLA 只看過 8–10 公分的牆，沒有重新訓練。"]
    return "\n".join(L) + "\n"


def summary_line(a: dict) -> str:
    r = a["rules"]["inner"]
    return "analyze_s6rc: near items: " + "; ".join(f"{k.split('_')[0]} {_pp(p.get('mean', p.get('diff')))} pp {p['verdict']}"
                                                   for k, p in r.items())


def smoke(root: Path = SMOKE_ROOT, new_pins=None) -> int:
    conds, _, csha = SJ.load_conds(True)
    ids = [int(c["id"]) for c in conds]
    parts = []
    for g in ("base", "A", "AL", "Ao", "ALo"):
        sdir = root / f"{E.name(g, 1)}_r1"
        if not (sdir / "status.json").is_file():
            continue
        if g == "base":
            parts.append(f"base {strict(check_base_shard(sdir, 1, csha, ids, smoke=True))}/{len(ids)}")
            continue
        out = check_model_shard(sdir, g, 1, 1, csha, ids, new_pins, smoke=True)
        parts.append(f"{g} " + ", ".join(f"{m} {strict(e)}/{len(e)} open {'/'.join(map(str, SJ.gate_counts(d, e)))}"
                                        for m, (e, d) in out.items()))
    assert parts, f"no smoke shard under {root}"
    print("analyze_s6rc --smoke: structure ok; " + "; ".join(parts))
    return 0


def main(argv=None, out_root: Path = OUT_ROOT, **kw):
    ap = argparse.ArgumentParser(description="Study 6 RL-unseen cup positions analysis.")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if a.smoke:
        return smoke(kw.get("smoke_root", SMOKE_ROOT), kw.get("new_pins"))
    miss = missing(kw.get("root", NEW_ROOT))
    if miss:
        print(f"analyze_s6rc: {len(miss)} shards missing or not complete ({', '.join(miss[:6])}{' ...' if len(miss) > 6 else ''}); "
              "nothing written")
        return 2
    res = analyze(**kw)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "analysis_s6rc.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    (out_root / "report_s6rc_fragment.md").write_text(markdown(res))
    print(f"{summary_line(res)} -> {out_root / 'analysis_s6rc.json'}, {out_root / 'report_s6rc_fragment.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
