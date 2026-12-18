"""Study 6 gate redesign, analysis (CPU; DESIGN_gate_redesign_20261211.md sections 6, 7, 9).

Reads the 5 shards runs/study6/gate_redesign/test/A900_s<k>/ (status complete, mismatch 0, pinned conds, eval json and dec_log
sha256 == status.json, episode ids == the test file's) and the references runs/study6/joint_gate/det/A900_s<k>_r{1,2}/
{always_on,lcb05} (per model: mean rate of the two repeats). Writes runs/study6/gate_redesign/analysis_s6g.json and
report_s6g_fragment.md (Traditional Chinese). Per mode: strict success per model and pooled; paired differences vs both
references (mean, 95% t(4) interval, same-sign models, verdict rule of analyze_s6j); gate open share overall and by stage;
first 2 decisions after the grasp both open; flip rate; outcomes and the furthest stage of failures. Descriptive, uncorrected.
--smoke: checks the smoke shard's structure (no references) and prints open shares.

Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/gate_redesign/analyze_s6g.py [--smoke]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import json  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/joint_gate"))
import analyze_s6j as AJ  # noqa: E402

sys.path.insert(0, str(HERE))
import eval_s6g as G  # noqa: E402

J, AN = G.J, AJ.AN
OUT_ROOT = ROOT / "runs/study6/gate_redesign"
SHARDS = ROOT / G.OUT_REL
SMOKE_SHARD = ROOT / G.SMOKE_REL / "A900_s1"
REF_ROOT = ROOT / J.OUT_REL / "det"
REFS = ("always_on", "lcb05")
LABEL = {"off": "殘差全關", "rand42": "隨機放行 42%", "ucb05": "預設開、有把握才關", "avg3": "看最近三次",
         "lift_open": "抬杯期間強制開", "always_on": "常開（12/11，兩輪平均）", "lcb05": "原本的閘門（12/11，兩輪平均）"}


def running(dec_log: list, eps: list, n_env: int = 16) -> list:
    """Per episode: [(stage, on)] of the decisions taken while it ran (16 m < length), in decision order."""
    by_b = {}
    for dl in dec_log:
        by_b.setdefault(dl["batch"], []).append(dl)
    out = []
    for j, ep in enumerate(eps):
        bi, jj = divmod(j, n_env)
        out.append([(int(dl["stage"][jj]), bool(dl["on"][jj])) for dl in sorted(by_b.get(bi, []), key=lambda d: d["m"])
                    if 16 * dl["m"] < int(ep["length"])])
    return out


def grasp_flip(seqs: list) -> dict:
    """Grasped episodes (first decision with stage >= 1 and >= 2 running decisions from there): count and how many had both of
    the first 2 decisions from the grasp open; flips = consecutive running decision pairs (all episodes) where on changes."""
    g = [0, 0]
    fl = [0, 0]
    for s in seqs:
        i = next((t for t, (st, _) in enumerate(s) if st >= 1), None)
        if i is not None and len(s) - i >= 2:
            g[1] += 1
            g[0] += int(s[i][1] and s[i + 1][1])
        fl[0] += sum(a[1] != b[1] for a, b in zip(s, s[1:]))
        fl[1] += max(len(s) - 1, 0)
    return {"first2_open": g, "flips": fl}


def gate_stats(pairs: list) -> dict:
    """pairs = [(eps, dec_log)] -> open share pooled + by stage, grasp / flip counts."""
    by_stage = [[0, 0] for _ in AJ.STAGE_LABEL]
    seqs = []
    for eps, dl in pairs:
        for s, (a, b) in enumerate(AJ.stage_gate(dl, eps)):
            by_stage[s][0] += a
            by_stage[s][1] += b
        seqs += running(dl, eps)
    return {"pooled": [sum(a for a, _ in by_stage), sum(b for _, b in by_stage)], "by_stage": by_stage, **grasp_flip(seqs)}


def analyze(shards: Path = SHARDS, ref_root: Path = REF_ROOT) -> dict:
    conds, cpath, csha = J.load_conds(False)
    ids = [int(c["id"]) for c in conds]
    data = {}
    for k in J.MODELS:
        sdir = shards / f"A900_s{k}"
        st = json.loads((sdir / "status.json").read_text())
        assert (st["model"], st["env_seed"], [e["mode_dir"] for e in st["modes"]]) == (f"A900_s{k}", k, list(G.MODES)), sdir
        for mode in G.MODES:
            data[mode, k] = [AJ.read_mode(sdir, mode, csha, ids)]
        for r in (1, 2):
            rdir = ref_root / f"A900_s{k}_r{r}"
            st = json.loads((rdir / "status.json").read_text())
            assert (st["model"], st["block"], st["rep"], st["env_seed"]) == (f"A900_s{k}", "det", r, J.env_seed("det", k, r)), rdir
            for mode in REFS:
                data.setdefault((mode, k), []).append(AJ.read_mode(rdir, mode, csha, ids))
    res = {}
    for mode in REFS + G.MODES:
        counts = [[sum(x["outcome"] == "strict" for x in eps) for eps, _ in data[mode, k]] for k in J.MODELS]
        rate = [sum(c) / (240 * len(c)) for c in counts]
        allep = [x for k in J.MODELS for eps, _ in data[mode, k] for x in eps]
        res[mode] = {"counts": counts, "model_rate": rate, "pooled": [sum(map(sum, counts)), len(allep)], **AN.failures(allep)}
        if mode != "always_on":
            res[mode]["gate"] = gate_stats([p for k in J.MODELS for p in data[mode, k]])
    for mode in G.MODES:
        for ref in REFS:
            p = AN.paired(res[mode]["model_rate"], res[ref]["model_rate"])
            v, same = AJ.verdict(p)
            res[mode][f"vs_{ref}"] = {**p, "verdict": v, "same_sign_models": same}
    return {"what": "S6 gate redesign analysis (DESIGN_gate_redesign_20261211.md section 7); descriptive, uncorrected",
            "conds": {"path": cpath, "sha256": csha, "n": len(conds)}, "modes": res}


# ---------------- report ----------------

def reading(mode: str, ref: str, v: str) -> str:
    """DESIGN section 7 pre-stated readings."""
    if mode == "off":
        return "只報數字（下限）"
    if mode == "rand42" and ref == "lcb05":
        return {"看不出效果": "看不出評論家挑時機比擲銅板好", "有效果（負）": "評論家有在挑"}.get(v, v)
    if mode != "rand42" and ref == "always_on":
        return {"看不出效果": "追平常開", "有效果（負）": "仍然比常開差", "有效果（正）": "比常開好"}[v]
    return v


def _pct(kn) -> str:
    return AJ._pct(kn)


def _n(c: list) -> str:
    return str(c[0]) if len(c) == 1 else f"{sum(c) / len(c):g}"


def markdown(a: dict) -> str:
    m = a["modes"]
    L = ["## 重新設計的評估閘門（共同訓練 90 萬步模型，18 公分等高牆）", "",
         f"題目檔 `{a['conds']['path']}`（sha256 `{a['conds']['sha256']}`），240 題；5 個訓練好的模型（訓練種子 1–5），"
         "每種模式每個模型評估 1 輪，演員取平均動作，環境種子＝模型編號（和 12/11 閘門實驗甲區塊第 1 輪相同）。"
         "五種新模式在同一個程序裡依序跑：殘差全關、隨機放行 42%（每個環境每次決策擲一次）、預設開、有把握才關"
         "（10 個評論家平均好處加半個標準差仍小於 0 才關）、看最近三次（這次和前兩次的平均好處大於 0 才開）、"
         "抬杯期間強制開（原本的條件成立，或已夾起、還沒越過牆）。對照基準是 12/11 跑的常開和原本的閘門，各兩輪取平均。"
         "成功＝嚴格成功。所有數字都是描述性、未校正。", "",
         "### 1. 成功率", "",
         "| 模式 | 全部 | " + " | ".join(f"模型 {k}" for k in J.MODELS) + " |", "| :--- | ---: |" + " ---: |" * 5]
    for mode in G.MODES + REFS:
        L.append(f"| {LABEL[mode]} | {_pct(m[mode]['pooled'])} | " + " | ".join(_n(c) for c in m[mode]["counts"]) + " |")
    L += ["", "（基準兩列是兩輪的平均成功題數。）", "",
          "### 2. 同模型配對差（新模式 減 基準；百分點；95% 區間用 t 分布、自由度 4）", "",
          "| 模式 | 對照 | 平均差 | 95% 區間 | 逐模型差 | 和平均同號的模型數 | 事前寫定的說法 | 讀法 |",
          "| :--- | :--- | ---: | :--- | :--- | ---: | :--- | :--- |"]
    for mode in G.MODES:
        for ref in REFS:
            p = m[mode][f"vs_{ref}"]
            v = "—" if mode == "off" else p["verdict"]
            L.append(f"| {LABEL[mode]} | {LABEL[ref]} | {100 * p['mean']:+.1f} | [{100 * p['ci95'][0]:+.1f}, {100 * p['ci95'][1]:+.1f}] | "
                     + " ".join(f"{100 * d:+.1f}" for d in p["per_seed"]) + f" | {p['same_sign_models']}/5 | {v} | "
                     + reading(mode, ref, p["verdict"]) + " |")
    L += ["", "說法規則（事前寫定）：區間不含 0 且 5 個模型至少 4 個同號，才說「有效果」（正或負）；否則說「看不出效果」。"
          "殘差全關只報數字，當作下限。三種新設計之間不排名，除非區間不重疊。", "",
          "### 3. 閘門放行比例（只算回合還在進行的決策）", "",
          "| 模式 | 全部 | " + " | ".join(f"階段 {s}：{lab}" for s, lab in enumerate(AJ.STAGE_LABEL)) + " |", "| :--- | ---: |" + " ---: |" * 5]
    for mode in G.MODES + ("lcb05",):
        g = m[mode]["gate"]
        L.append(f"| {LABEL[mode]} | {_pct(g['pooled'])} | " + " | ".join(_pct(v) for v in g["by_stage"]) + " |")
    L += ["", "### 4. 夾到杯子之後", "",
          "「夾到杯子的回合」＝某次決策時階段已到 1 以上，且從那次起回合還進行至少 2 次決策。翻轉比例＝所有回合裡，"
          "相鄰兩次決策一開一關（或一關一開）的比例。", "",
          "| 模式 | 夾到後頭 2 次都放行 | 相鄰決策翻轉比例 |", "| :--- | ---: | ---: |"]
    for mode in G.MODES + ("lcb05",):
        g = m[mode]["gate"]
        L.append(f"| {LABEL[mode]} | {_pct(g['first2_open'])} | {_pct(g['flips'])} |")
    L += ["", "### 5. 失敗類型", "",
          "回合結果：`strict` 嚴格成功、`timeout` 時間到、`fall` 杯子掉落。失敗回合最遠到的階段："
          "0 沒夾到、1 夾到但沒抬過牆頂、2 抬過牆頂但沒越過牆、3 越過牆但沒放進托盤、4 進托盤但不符合嚴格判定。"
          "基準兩列是兩輪合計（480 回合 × 5 個模型）。", "",
          "| 模式 | 回合結果 | 失敗回合最遠階段 0/1/2/3/4 |", "| :--- | :--- | :--- |"]
    for mode in G.MODES + REFS:
        st = "/".join(str(m[mode]["fail_max_stage"].get(str(i), 0)) for i in range(5))
        L.append(f"| {LABEL[mode]} | {', '.join(f'{kk} {v}' for kk, v in sorted(m[mode]['outcome'].items()))} | {st} |")
    L += ["", "### 限制", "",
          "- 基準是 12/11 在別的程序裡跑的；同一個模型、同一批題目、同一個種子重跑，成功題數會差 0–10 題（240 題中）。",
          "- 這批 240 題是第三次使用；新設計是看過這批題目上的紀錄之後才設計的，所以這次的結果偏樂觀，不能當成沒看過題目的成績。",
          "- 評論家吃的是模擬器的特權狀態，真機拿不到。",
          "- 「抬杯期間強制開」還需要「現在是哪個階段」的訊號，模擬器裡有，真機要另外判斷。",
          "- 模型和評論家都沒看過 18 公分的牆。",
          "- 只有 5 個訓練好的模型，每種模式只評估 1 輪。"]
    return "\n".join(L) + "\n"


def smoke(sdir: Path = SMOKE_SHARD) -> int:
    """Structure of the smoke shard (no references): complete, smoke, 5 modes in order, mismatch 0, sha256s, ids; open shares."""
    conds, _, csha = J.load_conds(True)
    ids = [int(c["id"]) for c in conds]
    st = json.loads((sdir / "status.json").read_text())
    assert st["stopped"] == "complete" and st["termination_mismatch"] == 0 and st["smoke"] is True, sdir
    assert st["conds"]["sha256"] == csha and st["enable_enhanced_determinism"] is False, sdir
    assert [e["mode_dir"] for e in st["modes"]] == list(G.MODES), sdir
    parts = []
    for e in st["modes"]:
        assert e["termination_mismatch"] == 0 and len(e["files"]) == 5, e["mode_dir"]
        for rel, h in e["files"].items():
            assert AN.sha256_file(sdir / rel) == h, f"{sdir / rel}: sha256 changed"
        mode = e["mode_dir"]
        eps = json.loads((sdir / mode / "eval/eval_00900096.json").read_text())["episodes"]
        dl = json.loads((sdir / mode / "dec_log.json").read_text())
        assert [int(x["cond"]) for x in eps] == ids, f"{mode}: episode ids"
        assert all({"a_mean", "a_std", "lcb05", "on", "stage"} <= d.keys() and d["mode"] == mode for d in dl), mode
        on_k, dec_n = J.gate_counts(dl, eps)
        assert (on_k, dec_n) == (e["on_k"], e["dec_n"]) and (mode != "off" or on_k == 0), mode
        ok = sum(x["outcome"] == "strict" for x in eps)
        parts.append(f"{mode} {ok}/{len(eps)} strict, open {on_k}/{dec_n}")
    print("analyze_s6g --smoke: structure ok; " + "; ".join(parts))
    return 0


def main(argv=None, shards: Path = SHARDS, ref_root: Path = REF_ROOT, out_root: Path = OUT_ROOT, smoke_dir: Path = SMOKE_SHARD):
    argv = sys.argv[1:] if argv is None else argv
    assert argv in ([], ["--smoke"]), "usage: analyze_s6g.py [--smoke]"
    if argv:
        return smoke(smoke_dir)
    a = analyze(shards, ref_root)
    (out_root / "analysis_s6g.json").write_text(json.dumps(a, indent=1) + "\n")
    (out_root / "report_s6g_fragment.md").write_text(markdown(a))
    print("analyze_s6g: " + "; ".join(f"{mode} {100 * a['modes'][mode]['pooled'][0] / a['modes'][mode]['pooled'][1]:.1f}% "
                                      f"vs on {100 * a['modes'][mode]['vs_always_on']['mean']:+.1f} pp "
                                      f"vs gate {100 * a['modes'][mode]['vs_lcb05']['mean']:+.1f} pp" for mode in G.MODES)
          + f" -> {out_root / 'analysis_s6g.json'}, {out_root / 'report_s6g_fragment.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
