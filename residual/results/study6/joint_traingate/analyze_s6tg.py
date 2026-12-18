"""Study 6 joint training with a training-time gate, analysis (CPU; DESIGN_joint_traingate_20261212.md section 4).
Descriptive, uncorrected.

Reads the 10 new shards runs/study6/joint_traingate/eval/det/A900_s<k>_r<r>/ and, as reference, the A1000h shards of the
high-wall evaluation runs/study6/highwall_eval/test/JG/det/A900_s<k>_r<r>/ (same evaluator eval_s6j.run, same 240 items, same
env seeds), each through analyze_s6j.read_mode (status complete, every termination_mismatch 0, pinned conds sha256, smoke false,
eval json / dec_log sha256 == status.json, episode ids == the test file's) plus: status model / block / rep / env_seed, and
status checkpoint == the AG1000h_s<k> pin (CKPT_PINS_s6tg.json) resp. the A1000h_s<k> p1000k pin (highwall_eval/CKPT_PINS.json).
Unit = per model the mean strict-success rate of its 2 repeats. Writes runs/study6/joint_traingate/analysis_s6tg.json and
report_s6tg_fragment.md (Traditional Chinese):
  cells A/on (甲), A/lcb05 (乙), AG/on (丙), AG/lcb05 (丁): counts per model and repeat, pooled;
  Q1 丙 - 甲: independent trainings, analyze_s6h.welch (the high-wall analysis' method for two independent groups of 5
     trainings); verdict: interval excludes 0 -> 有效果（正/負）, else 看不出效果; same-seed differences listed, not paired;
     丁 - 甲 numbers only (Welch), no verdict;
  Q2 丁 - 丙 paired by model (analyze_s6f.paired, t(4)), analyze_s6j.verdict (interval excludes 0 and >= 4 of 5 same sign);
     乙 - 甲 next to it;
  evaluation gate (lcb05 rows, both groups): open share pooled and by stage, first 2 decisions after the grasp both open,
     flip rate (analyze_s6g.gate_stats);
  training gate: from runs/study6/joint_traingate/train/AG1000h_s<k>/logs/train_gate.jsonl, open / forced / pass-by-advantage
     share per 100,000-step bin, by stage group (stage 0-1, stage 2-4, all);
  failures: outcome counts and the furthest stage of failed episodes per cell.
--smoke: structure of the smoke shard runs/study6/joint_traingate/eval_smoke/det/A900_s1_r1 only.

Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/joint_traingate/analyze_s6tg.py [--smoke]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import json  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/highwall_eval"))
sys.path.insert(0, str(ROOT / "results/study6/gate_redesign"))
sys.path.insert(0, str(HERE))
import analyze_s6g as AGs  # noqa: E402
import analyze_s6h as AH  # noqa: E402
import eval_s6tg as E  # noqa: E402

AJ, AN, SJ = AGs.AJ, AGs.AN, E.SJ
NEW_ROOT = ROOT / E.OUT_REL[False] / "det"
REF_ROOT = ROOT / "runs/study6/highwall_eval/test/JG/det"
REF_PINS = ROOT / "results/study6/highwall_eval/CKPT_PINS.json"
SMOKE_SHARD = ROOT / E.OUT_REL[True] / "det/A900_s1_r1"
TRAIN_ROOT = ROOT / "runs/study6/joint_traingate/train"
OUT_ROOT = ROOT / "runs/study6/joint_traingate"
SEEDS, REPS, MODES = E.SEEDS, E.REPS, SJ.MODES
GROUPS = ("A", "AG")
CELLS = {("A", "always_on"): "甲", ("A", "lcb05"): "乙", ("AG", "always_on"): "丙", ("AG", "lcb05"): "丁"}
GROUP_LABEL = {"A": "沒有訓練閘門（A1000h，高牆評估）", "AG": "有訓練閘門（AG1000h，這次）"}
MODE_LABEL = {"always_on": "殘差常開", "lcb05": "加評估閘門"}
STAGE_GROUPS = {"lt2": "階段 0–1（還沒抬過牆頂）", "ge2": "階段 2–4（抬過牆頂之後）", "all": "全部"}
BIN = 100000


def pin_of(group: str, k: int, ref_pins: Path = REF_PINS, new_pins: Path = ROOT / E.PINS_REL) -> dict:
    if group == "AG":
        (c,) = E.load_pins(new_pins)[f"AG1000h_s{k}"]
    else:
        (c,) = [c for c in json.loads(Path(ref_pins).read_text())["ckpts"][f"A1000h_s{k}"] if c["tag"] == "p1000k"]
    return {x: c[x] for x in E.CK_KEYS}


def read_group(root: Path, group: str, csha: str, ids: list, **pins) -> dict:
    """{(mode, k): [(eps, dec_log) of r1, r2]}, every shard checked (module docstring)."""
    data = {}
    for k in SEEDS:
        want = pin_of(group, k, **pins)
        for r in REPS:
            sdir = root / f"A900_s{k}_r{r}"
            st = json.loads((sdir / "status.json").read_text())
            assert (st["model"], st["block"], st["rep"], st["env_seed"]) == (f"A900_s{k}", "det", r, SJ.env_seed("det", k, r)), sdir
            assert st["checkpoint"] == want, f"{sdir}: checkpoint != the {group} pin"
            for mode in MODES:
                data.setdefault((mode, k), []).append(AJ.read_mode(sdir, mode, csha, ids))
    return data


def welch_verdict(w: dict) -> str:
    lo, hi = w["ci95"]
    return "有效果（正）" if lo > 0 else "有效果（負）" if hi < 0 else "看不出效果"


def train_gate(train_root: Path = TRAIN_ROOT) -> dict:
    """[on, forced, pass_by_adv, n] per 100,000-step bin and stage group, pooled over the 5 AG runs (health check passed,
    start step 100,000 asserted per run)."""
    import yaml

    bins = {}
    for k in SEEDS:
        run = train_root / f"AG1000h_s{k}"
        assert json.loads((run / "check_s6tg_train.json").read_text())["pass"] is True, f"{run}: health check not passed"
        start = yaml.safe_load((run / "config.yaml").read_text())["train_gate"]["start_step"]
        assert start == 100000, f"{run}: start step {start}"
        for line in (run / "logs/train_gate.jsonl").read_text().splitlines():
            row = json.loads(line)
            b = bins.setdefault(str(row["env_steps"] // BIN), {g: [0, 0, 0, 0] for g in STAGE_GROUPS})
            for s, on, f, p in zip(row["stage"], row["on"], row["forced"], row["pass_by_adv"]):
                for g in ("lt2" if s < 2 else "ge2", "all"):
                    c = b[g]
                    c[0], c[1], c[2], c[3] = c[0] + on, c[1] + f, c[2] + p, c[3] + 1
    return {"bin_steps": BIN, "bins": dict(sorted(bins.items(), key=lambda kv: int(kv[0]))), "start_step": 100000}


def analyze(new_root: Path = NEW_ROOT, ref_root: Path = REF_ROOT, train_root: Path = TRAIN_ROOT, **pins) -> dict:
    conds, cpath, csha = SJ.load_conds(False)
    ids = [int(c["id"]) for c in conds]
    data = {"A": read_group(ref_root, "A", csha, ids, **pins), "AG": read_group(new_root, "AG", csha, ids, **pins)}
    cells = {}
    for (g, mode), lab in CELLS.items():
        d = data[g]
        counts = [[sum(x["outcome"] == "strict" for x in eps) for eps, _ in d[mode, k]] for k in SEEDS]
        allep = [x for k in SEEDS for eps, _ in d[mode, k] for x in eps]
        c = {"label": lab, "counts": counts, "model_rate": [sum(n) / (len(ids) * len(n)) for n in counts],
             "pooled": [sum(map(sum, counts)), len(allep)], **AN.failures(allep)}
        if mode == "lcb05":
            c["gate"] = AGs.gate_stats([p for k in SEEDS for p in d[mode, k]])
        cells[f"{g}/{mode}"] = c
    rate = lambda key: cells[key]["model_rate"]  # noqa: E731
    q1 = AH.welch(rate("AG/always_on"), rate("A/always_on"))
    q1.update(verdict=welch_verdict(q1), same_seed_diffs=[a - b for a, b in zip(rate("AG/always_on"), rate("A/always_on"))])
    q2 = {}
    for g in GROUPS:
        p = AN.paired(rate(f"{g}/lcb05"), rate(f"{g}/always_on"))
        v, same = AJ.verdict(p)
        q2[g] = {**p, "verdict": v, "same_sign_models": same}
    return {"what": "S6 joint training with a training-time gate, analysis (DESIGN_joint_traingate_20261212.md section 4); "
                    "descriptive, uncorrected",
            "conds": {"path": cpath, "sha256": csha, "n": len(conds)}, "cells": cells,
            "q1_AG_on_minus_A_on": q1, "AG_gate_minus_A_on_numbers_only": AH.welch(rate("AG/lcb05"), rate("A/always_on")),
            "q2_gate_minus_on": q2, "train_gate": train_gate(train_root)}


# ---------------- report ----------------

def _pp(x: float) -> str:
    return f"{round(100 * x, 1) + 0.0:+.1f}"  # + 0.0: no "-0.0" from float noise


def _ci(c: list) -> str:
    return f"[{_pp(c[0])}, {_pp(c[1])}]"


def _share(c: list, i: int) -> str:
    return f"{100 * c[i] / c[3]:.1f}%" if c[3] else "—"


def markdown(a: dict) -> str:
    c, q1, q2 = a["cells"], a["q1_AG_on_minus_A_on"], a["q2_gate_minus_on"]
    L = ["## 訓練時就帶閘門的共同訓練（18 公分等高牆）", "",
         f"題目檔 `{a['conds']['path']}`（sha256 `{a['conds']['sha256']}`），240 題。兩組各 5 個訓練好的模型（訓練種子 1–5），"
         "都訓練 100 萬步、牆高 4–20 公分。唯一的差別：「有訓練閘門」那組在 10 萬步之後，每次訓練決策先問 10 個評論家，"
         "平均認為殘差有好處才加（另外隨機強制加 10%）；「沒有訓練閘門」那組 10 萬步之後殘差一律加上。"
         "評估都用第 100 萬步存檔、演員取平均動作、每個模型 2 輪，每輪先跑「殘差常開」再跑「加評估閘門」"
         "（10 個評論家平均好處減半個標準差仍大於 0 才加殘差）。每個模型取 2 輪平均成功率當一個單位。"
         "成功＝嚴格成功。所有數字都是描述性、未校正。", "",
         "### 1. 四格成功率（5 個模型、2 輪合計）", "",
         "| 組別 | 殘差常開 | 加評估閘門 |", "| :--- | ---: | ---: |"]
    for g in GROUPS:
        L.append(f"| {GROUP_LABEL[g]} | {CELLS[g, 'always_on']}：{AJ._pct(c[g + '/always_on']['pooled'])} | "
                 f"{CELLS[g, 'lcb05']}：{AJ._pct(c[g + '/lcb05']['pooled'])} |")
    L += ["", "逐模型（成功題數／240，第 1 輪、第 2 輪）：", "",
          "| 格 | " + " | ".join(f"模型 {k}" for k in SEEDS) + " |", "| :--- |" + " :--- |" * 5]
    for (g, mode), lab in CELLS.items():
        L.append(f"| {lab}：{GROUP_LABEL[g]}，{MODE_LABEL[mode]} | " + " | ".join(f"{x}、{y}" for x, y in c[f"{g}/{mode}"]["counts"]) + " |")
    L += ["", "### 2. 問題一：訓練閘門有沒有讓共同訓練模型變好？（丙 減 甲）", "",
          "兩組是各自獨立的訓練，同一個種子不配對，區間用 Welch 方法（95%），和高牆評估比較兩組獨立訓練的方法相同。"
          "說法規則（事前寫定）：區間不含 0 才說「有效果」（正或負），否則說「看不出效果」。", "",
          "| 丙 平均 | 甲 平均 | 差（百分點） | 95% 區間 | 說法 |", "| ---: | ---: | ---: | :--- | :--- |",
          f"| {100 * q1['new_mean']:.1f}% | {100 * q1['old_mean']:.1f}% | {_pp(q1['diff'])} | {_ci(q1['ci95'])} | {q1['verdict']} |", "",
          "同種子的差（只列出來；兩次訓練在 10 萬步之後規則不同，不是配對）："
          + " ".join(f"模型 {k} {_pp(d)}" for k, d in zip(SEEDS, q1["same_seed_diffs"])), ""]
    w = a["AG_gate_minus_A_on_numbers_only"]
    L += [f"丁 減 甲（只報數字，不下結論）：{_pp(w['diff'])} 百分點，Welch 95% 區間 {_ci(w['ci95'])}。", "",
          "### 3. 問題二：訓練時帶過閘門的模型，評估時再加閘門還會不會變差？（丁 減 丙）", "",
          "同一個模型配對（加評估閘門 減 殘差常開），95% 區間用 t 分布、自由度 4。說法規則（事前寫定）："
          "區間不含 0 且 5 個模型至少 4 個同號，才說「有效果」（正或負）；否則說「看不出效果」。", "",
          "| 組別 | 平均差 | 95% 區間 | 逐模型差 | 同號模型數 | 說法 |", "| :--- | ---: | :--- | :--- | ---: | :--- |"]
    for g, lab in (("AG", "丁 減 丙（有訓練閘門）"), ("A", "乙 減 甲（沒有訓練閘門，對照）")):
        p = q2[g]
        L.append(f"| {lab} | {_pp(p['mean'])} | {_ci(p['ci95'])} | " + " ".join(_pp(d) for d in p["per_seed"])
                 + f" | {p['same_sign_models']}/5 | {p['verdict']} |")
    L += ["", "### 4. 評估閘門的放行情形（加評估閘門那一格，只算回合還在進行的決策）", "",
          "| 組別 | 全部 | " + " | ".join(f"階段 {s}：{lab}" for s, lab in enumerate(AJ.STAGE_LABEL)) + " | 夾到後頭 2 次都放行 | 相鄰決策翻轉比例 |",
          "| :--- | ---: |" + " ---: |" * 7]
    for g in GROUPS:
        x = c[f"{g}/lcb05"]["gate"]
        L.append(f"| {GROUP_LABEL[g]} | {AJ._pct(x['pooled'])} | " + " | ".join(AJ._pct(v) for v in x["by_stage"])
                 + f" | {AJ._pct(x['first2_open'])} | {AJ._pct(x['flips'])} |")
    L += ["", "「夾到後頭 2 次」：某次決策時階段已到 1 以上，且從那次起回合還進行至少 2 次決策的回合裡，頭 2 次都放行的比例。"
          "翻轉比例：相鄰兩次決策一開一關（或一關一開）的比例。", "",
          "### 5. 訓練閘門（有訓練閘門那組，5 個模型合計，每 10 萬步一段）", "",
          "前 10 萬步是原本的規則（殘差以機率「步數／10 萬」隨機加上），閘門只記錄不決定；之後才由閘門決定。"
          "「評論家認為有好處」＝ 10 個評論家的平均好處大於 0。", "",
          "| 訓練步數 | 範圍 | 決策數 | 放行 | 強制開 | 評論家認為有好處 |", "| :--- | :--- | ---: | ---: | ---: | ---: |"]
    for b, v in a["train_gate"]["bins"].items():
        lo = int(b) * BIN
        for g, lab in STAGE_GROUPS.items():
            x = v[g]
            L.append(f"| {lo // 10000}–{(lo + BIN) // 10000} 萬 | {lab} | {x[3]} | {_share(x, 0)} | {_share(x, 1)} | {_share(x, 2)} |")
    L += ["", "### 6. 失敗類型", "",
          "回合結果：`strict` 嚴格成功、`timeout` 時間到、`fall` 杯子掉落。失敗回合最遠到的階段："
          "0 沒夾到、1 夾到但沒抬過牆頂、2 抬過牆頂但沒越過牆、3 越過牆但沒放進托盤、4 進托盤但不符合嚴格判定。", "",
          "| 格 | 回合結果 | 失敗回合最遠階段 0/1/2/3/4 |", "| :--- | :--- | :--- |"]
    for (g, mode), lab in CELLS.items():
        x = c[f"{g}/{mode}"]
        st = "/".join(str(x["fail_max_stage"].get(str(i), 0)) for i in range(5))
        L.append(f"| {lab}：{GROUP_LABEL[g]}，{MODE_LABEL[mode]} | {', '.join(f'{kk} {vv}' for kk, vv in sorted(x['outcome'].items()))} | {st} |")
    L += ["", "### 7. 限制", "",
          "- 這批 240 題是第五次使用。",
          "- 對照組（沒有訓練閘門）的數字來自今天稍早高牆評估的另一批程序；同一個模型重跑，成功題數本來就會差 0–10 題。",
          "- 兩組各只有 5 個訓練好的模型，數字是描述性、未校正。",
          "- 同種子的兩次訓練從 10 萬步之後規則不同，不構成配對。",
          "- 評論家用了模擬器的特權狀態（含真實牆位置與高度），真機拿不到。",
          "- 只測了一種訓練閘門（寬鬆）、一個切換點（10 萬步）、一個強制開機率（0.10）。"]
    return "\n".join(L) + "\n"


def smoke(sdir: Path = SMOKE_SHARD, **pins) -> int:
    """Structure of the smoke shard: complete, smoke, model 1 r1 env_seed 1, 2 modes in order, mismatch 0, sha256s, ids,
    gate counts, checkpoint == the AG1000h_s1 pin."""
    conds, _, csha = SJ.load_conds(True)
    ids = [int(c["id"]) for c in conds]
    st = json.loads((sdir / "status.json").read_text())
    assert st["stopped"] == "complete" and st["termination_mismatch"] == 0 and st["smoke"] is True, sdir
    assert (st["model"], st["block"], st["rep"], st["env_seed"]) == ("A900_s1", "det", 1, 1), sdir
    assert st["conds"]["sha256"] == csha and st["enable_enhanced_determinism"] is False, sdir
    assert st["checkpoint"] == pin_of("AG", 1, **pins), f"{sdir}: checkpoint != the AG1000h_s1 pin"
    assert [e["mode_dir"] for e in st["modes"]] == list(MODES), sdir
    parts = []
    for e in st["modes"]:
        assert e["termination_mismatch"] == 0 and len(e["files"]) == 5, e["mode_dir"]
        for rel, h in e["files"].items():
            assert AN.sha256_file(sdir / rel) == h, f"{sdir / rel}: sha256 changed"
        mode = e["mode_dir"]
        (rel,) = [r for r in e["files"] if "/eval/eval_" in f"/{r}"]
        eps = json.loads((sdir / rel).read_text())["episodes"]
        dl = json.loads((sdir / mode / "dec_log.json").read_text())
        assert [int(x["cond"]) for x in eps] == ids, f"{mode}: episode ids"
        on_k, dec_n = SJ.gate_counts(dl, eps)
        assert (on_k, dec_n) == (e["on_k"], e["dec_n"]) and (mode == "lcb05" or on_k == dec_n), mode
        parts.append(f"{mode} {sum(x['outcome'] == 'strict' for x in eps)}/{len(eps)} strict, open {on_k}/{dec_n}")
    print("analyze_s6tg --smoke: structure ok; " + "; ".join(parts))
    return 0


def main(argv=None, out_root: Path = OUT_ROOT, smoke_dir: Path = SMOKE_SHARD, **kw):
    argv = sys.argv[1:] if argv is None else argv
    assert argv in ([], ["--smoke"]), "usage: analyze_s6tg.py [--smoke]"
    pins = {k: kw.pop(k) for k in ("ref_pins", "new_pins") if k in kw}
    if argv:
        return smoke(smoke_dir, **pins)
    a = analyze(**kw, **pins)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "analysis_s6tg.json").write_text(json.dumps(a, indent=1) + "\n")
    (out_root / "report_s6tg_fragment.md").write_text(markdown(a))
    q1, q2 = a["q1_AG_on_minus_A_on"], a["q2_gate_minus_on"]["AG"]
    print(f"analyze_s6tg: Q1 AG on - A on {_pp(q1['diff'])} pp {_ci(q1['ci95'])} {q1['verdict']}; "
          f"Q2 AG gate - on {_pp(q2['mean'])} pp {_ci(q2['ci95'])} {q2['verdict']} -> {out_root / 'analysis_s6tg.json'}, "
          f"{out_root / 'report_s6tg_fragment.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
