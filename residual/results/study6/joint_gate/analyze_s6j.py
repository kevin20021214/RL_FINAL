"""Study 6 joint-model evaluation gate, analysis (CPU; DESIGN_joint_gate_20261211.md section 6).

Reads the 25 shards under runs/study6/joint_gate/<block>/A900_s<k>_r<r>/ (status complete, every termination_mismatch 0, conds
sha256 == the pinned test file, smoke false, eval json and dec_log sha256 == status.json, episode ids == the test file's) and
writes runs/study6/joint_gate/analysis_s6j.json + report_s6j_fragment.md (Traditional Chinese). Per block (det, stoch):
  1. success (outcome == "strict") per mode: all / near (cells 0-2) / far (cells 3-9), per model per repeat;
  2. paired difference lcb05 - always_on: per model the mean rate over repeats, then the 5 differences: mean, 95% t(4)
     interval (analyze_s6f.paired); verdict (DESIGN section 6): interval excludes 0 AND at least 4 of 5 models have the
     sign of the mean -> "有效果（正）" / "有效果（負）", else "看不出效果";
  3. gate on-rate of the lcb05 mode, pooled and by the task stage at the decision;
  4. item flips: (model, repeat, item) with always_on fail + lcb05 success, and the reverse;
  5. outcome counts and the furthest stage of the failures (analyze_s6f.failures).
Also det r=1 always_on vs the 12/10 per-model counts (results/study6/fixed_wall/results_h180/analysis_s6f.json).
--check-r1 K: the driver's stop check for model K only (exit 1 if |count - 12/10 count| > 24).
Descriptive, uncorrected.

Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/joint_gate/analyze_s6j.py [--check-r1 K]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import json  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/fixed_wall"))
import analyze_s6f as AN  # noqa: E402

sys.path.insert(0, str(HERE))
import eval_s6j as J  # noqa: E402

OUT_ROOT = ROOT / J.OUT_REL
REF = ROOT / "results/study6/fixed_wall/results_h180/analysis_s6f.json"
R1_TOL = 24
MODE_LABEL = {"always_on": "常開", "lcb05": "加閘門"}
BLOCK_LABEL = {"det": "甲：確定性演員（取平均動作）", "stoch": "乙：隨機演員（照分布取樣）"}
STAGE_LABEL = ("還沒夾起杯子", "已夾起", "抬過牆頂", "越過牆", "在托盤上方或裡面")


def verdict(p: dict) -> tuple[str, int]:
    """DESIGN section 6: interval excludes 0 and >= 4 of the 5 per-model differences share the mean's sign."""
    s = (p["mean"] > 0) - (p["mean"] < 0)
    same = sum(d * s > 0 for d in p["per_seed"])
    if (p["ci95"][0] > 0 or p["ci95"][1] < 0) and same >= 4:
        return ("有效果（正）" if s > 0 else "有效果（負）"), same
    return "看不出效果", same


def ref_counts(path: Path = REF) -> dict:
    """12/10 per-model strict counts of A900 @900k on this test set (committed analysis_s6f.json)."""
    a = json.loads(Path(path).read_text())
    assert a["conds"]["sha256"] == J.TEST_SHA and a["wall_height_mm"] == J.MM
    return {k: a["rows"]["A900"]["per_seed"][f"s{k}"]["all"][0] for k in J.MODELS}


def read_mode(sdir: Path, mode: str, csha: str, ids: list) -> tuple[list, list]:
    eps, _ = AN.read_entry(sdir, "mode", mode, csha, ids)
    st = json.loads((sdir / "status.json").read_text())
    (e,) = [e for e in st["modes"] if e["mode_dir"] == mode]
    rel = f"{mode}/dec_log.json"
    assert AN.sha256_file(sdir / rel) == e["files"][rel], f"{sdir / rel}: sha256 changed"
    return eps, json.loads((sdir / rel).read_text())


def stage_gate(dec_log: list, eps: list, n_env: int = 16) -> list:
    """[on_k, dec_n] per task stage 0..4 at the decision, decisions while the episode ran (16 m < length)."""
    out = [[0, 0] for _ in STAGE_LABEL]
    for j, ep in enumerate(eps):
        bi, jj = divmod(j, n_env)
        for dl in dec_log:
            if dl["batch"] == bi and 16 * dl["m"] < int(ep["length"]):
                s = int(dl["stage"][jj])
                out[s][1] += 1
                out[s][0] += int(bool(dl["on"][jj]))
    return out


def block_result(root: Path, block: str, csha: str, ids: list, cell: dict) -> dict:
    reps = J.BLOCKS[block]
    eps = {}
    for k in J.MODELS:
        for r in reps:
            sdir = root / block / f"A900_s{k}_r{r}"
            st = json.loads((sdir / "status.json").read_text())
            assert (st["model"], st["block"], st["rep"], st["env_seed"]) == (f"A900_s{k}", block, r, J.env_seed(block, k, r)), sdir
            for mode in J.MODES:
                eps[mode, k, r] = read_mode(sdir, mode, csha, ids)
    res = {"modes": {}}
    for mode in J.MODES:
        per = {f"{k}r{r}": [(cell[int(x["cond"])], x["outcome"] == "strict") for x in eps[mode, k, r][0]]
               for k in J.MODELS for r in reps}
        t = AN.tally(per)
        model_rate = [sum(t["per_seed"][f"s{k}r{r}"]["all"][0] / t["per_seed"][f"s{k}r{r}"]["all"][1] for r in reps) / len(reps)
                      for k in J.MODELS]
        res["modes"][mode] = {**t, "model_rate": model_rate,
                              **AN.failures([x for k in J.MODELS for r in reps for x in eps[mode, k, r][0]])}
    p = AN.paired(res["modes"]["lcb05"]["model_rate"], res["modes"]["always_on"]["model_rate"])
    v, same = verdict(p)
    res["paired_lcb05_minus_always_on"] = {**p, "verdict": v, "same_sign_models": same}
    by_stage = [[0, 0] for _ in STAGE_LABEL]
    on = [0, 0]
    flips = {"on_fail_gate_ok": 0, "on_ok_gate_fail": 0, "per_shard": {}}
    for k in J.MODELS:
        for r in reps:
            ep_g, dl = eps["lcb05", k, r]
            for s, (a, b) in enumerate(stage_gate(dl, ep_g)):
                by_stage[s][0] += a
                by_stage[s][1] += b
            ok_on = [x["outcome"] == "strict" for x in eps["always_on", k, r][0]]
            ok_g = [x["outcome"] == "strict" for x in ep_g]
            f = [sum(not a and b for a, b in zip(ok_on, ok_g)), sum(a and not b for a, b in zip(ok_on, ok_g))]
            flips["per_shard"][f"s{k}r{r}"] = f
            flips["on_fail_gate_ok"] += f[0]
            flips["on_ok_gate_fail"] += f[1]
    for a, b in by_stage:
        on[0] += a
        on[1] += b
    res["gate_on"] = {"pooled": on, "by_stage": by_stage}
    res["flips"] = flips
    return res


def analyze(root: Path = OUT_ROOT, ref_path: Path = REF) -> dict:
    conds, cpath, csha = J.load_conds(False)
    ids = [int(c["id"]) for c in conds]
    cell = {int(c["id"]): int(c["cell"]) for c in conds}
    blocks = {b: block_result(root, b, csha, ids, cell) for b in J.BLOCKS}
    ref = ref_counts(ref_path)
    r1 = {f"s{k}": [blocks["det"]["modes"]["always_on"]["per_seed"][f"s{k}r1"]["all"][0], ref[k]] for k in J.MODELS}
    return {"what": "S6 joint-model evaluation gate analysis (DESIGN_joint_gate_20261211.md section 6); descriptive, uncorrected",
            "conds": {"path": cpath, "sha256": csha, "n": len(conds)}, "blocks": blocks,
            "det_r1_always_on_vs_20261210": r1}


def check_r1(k: int, root: Path = OUT_ROOT, ref_path: Path = REF) -> tuple[int, int, bool]:
    conds, _, csha = J.load_conds(False)
    eps, _ = AN.read_entry(root / "det" / f"A900_s{k}_r1", "mode", "always_on", csha, [int(c["id"]) for c in conds])
    n, ref = sum(x["outcome"] == "strict" for x in eps), ref_counts(ref_path)[k]
    return n, ref, abs(n - ref) <= R1_TOL


# ---------------- report ----------------

def _pct(kn) -> str:
    return f"{100 * kn[0] / kn[1]:.1f}%（{kn[0]}/{kn[1]}）" if kn[1] else "—"


def markdown(a: dict) -> str:
    L = ["## 評估閘門加在共同訓練 90 萬步模型上（18 公分等高牆）", "",
         f"題目檔 `{a['conds']['path']}`（sha256 `{a['conds']['sha256']}`），240 題；5 個訓練好的模型（訓練種子 1–5）。"
         "「常開」＝每次決策都加上殘差；「加閘門」＝每次決策先問模型自己的 10 個評論家，"
         "有把握（平均好處減半個標準差仍大於 0）才加殘差，否則這一次只用 DSRL 雜訊。"
         "兩種模式用同一個存檔、同一批題目、同一組亂數。成功＝嚴格成功。所有數字都是描述性、未校正。", ""]
    for b, x in a["blocks"].items():
        reps = J.BLOCKS[b]
        m = x["modes"]
        L += [f"### 區塊{BLOCK_LABEL[b]}（每個模型 {len(reps)} 輪）", "", "#### 1. 成功率", "",
              "| 模式 | 全部 | 近區（格 0–2） | 遠區（格 3–9） |", "| :--- | ---: | ---: | ---: |"]
        for mode in J.MODES:
            p = m[mode]["pooled"]
            L.append(f"| {MODE_LABEL[mode]} | {_pct(p['all'])} | {_pct(p['near'])} | {_pct(p['far'])} |")
        L += ["", "逐模型逐輪（成功題數／240）：", "",
              "| 模型 | " + " | ".join(f"第 {r} 輪 {MODE_LABEL[md]}" for r in reps for md in J.MODES) + " |",
              "| :--- |" + " ---: |" * (2 * len(reps))]
        for k in J.MODELS:
            L.append(f"| 模型 {k} | " + " | ".join(str(m[md]["per_seed"][f"s{k}r{r}"]["all"][0]) for r in reps for md in J.MODES) + " |")
        p = x["paired_lcb05_minus_always_on"]
        L += ["", "#### 2. 同模型配對差（加閘門 減 常開；每個模型先把各輪平均；百分點；95% 區間用 t 分布、自由度 4）", "",
              "| 平均差 | 95% 區間 | 逐模型差 | 和平均同號的模型數 | 事前寫定的說法 |", "| ---: | :--- | :--- | ---: | :--- |",
              f"| {100 * p['mean']:+.1f} | [{100 * p['ci95'][0]:+.1f}, {100 * p['ci95'][1]:+.1f}] | "
              + " ".join(f"{100 * d:+.1f}" for d in p["per_seed"]) + f" | {p['same_sign_models']}/5 | {p['verdict']} |",
              "", "說法規則（事前寫定）：區間不含 0 且 5 個模型至少 4 個同號，才說「有效果」（正或負）；否則說「看不出效果」。", "",
              "#### 3. 閘門放行比例（加閘門模式，只算回合還在進行的決策）", "",
              "| 全部 | " + " | ".join(f"階段 {s}：{lab}" for s, lab in enumerate(STAGE_LABEL)) + " |", "| ---: |" + " ---: |" * 5,
              f"| {_pct(x['gate_on']['pooled'])} | " + " | ".join(_pct(v) for v in x["gate_on"]["by_stage"]) + " |", "",
              "#### 4. 題目層級（模型 × 輪 × 題）", "",
              f"- 常開失敗、加閘門成功：{x['flips']['on_fail_gate_ok']} 次",
              f"- 常開成功、加閘門失敗：{x['flips']['on_ok_gate_fail']} 次", "",
              "#### 5. 失敗類型", "",
              "回合結果：`strict` 嚴格成功、`timeout` 時間到、`fall` 杯子掉落。失敗回合最遠到的階段："
              "0 沒夾到、1 夾到但沒抬過牆頂、2 抬過牆頂但沒越過牆、3 越過牆但沒放進托盤、4 進托盤但不符合嚴格判定。", "",
              "| 模式 | 回合結果 | 失敗回合最遠階段 0/1/2/3/4 |", "| :--- | :--- | :--- |"]
        for mode in J.MODES:
            st = "/".join(str(m[mode]["fail_max_stage"].get(str(i), 0)) for i in range(5))
            L.append(f"| {MODE_LABEL[mode]} | {', '.join(f'{kk} {v}' for kk, v in sorted(m[mode]['outcome'].items()))} | {st} |")
        L.append("")
    L += ["### 甲區塊第 1 輪「常開」和 12/10 晚上的重現", "",
          "| 模型 | 這次 | 12/10 | 差 |", "| :--- | ---: | ---: | ---: |"]
    for k in J.MODELS:
        n, ref = a["det_r1_always_on_vs_20261210"][f"s{k}"]
        L.append(f"| 模型 {k} | {n} | {ref} | {n - ref:+d} |")
    L += ["", "### 限制", "",
          "- 評論家吃的是模擬器的特權狀態（含真實牆位置與高度），真機拿不到。",
          "- 共同訓練時，殘差只在前 10 萬步有機會被關掉，之後一律開著；評論家對「不加殘差」的估計來自很早期的資料。",
          "- 模型和評論家都沒看過 18 公分的牆。",
          "- 這批 240 題是第二次使用。",
          "- 只有 5 個訓練好的模型；多輪評估只縮小評估雜訊，不縮小模型之間的差異。"]
    return "\n".join(L) + "\n"


def main(argv=None, root: Path = OUT_ROOT, ref_path: Path = REF):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        assert len(argv) == 2 and argv[0] == "--check-r1", "usage: analyze_s6j.py [--check-r1 K]"
        k = int(argv[1])
        n, ref, ok = check_r1(k, root, ref_path)
        print(f"check-r1 A900_s{k}: det r1 always_on {n}/240 vs 12/10 {ref}/240, diff {n - ref:+d} (limit {R1_TOL}) "
              + ("ok" if ok else "EXCEEDED"))
        return 0 if ok else 1
    a = analyze(root, ref_path)
    (root / "analysis_s6j.json").write_text(json.dumps(a, indent=1) + "\n")
    (root / "report_s6j_fragment.md").write_text(markdown(a))
    v = {b: x["paired_lcb05_minus_always_on"] for b, x in a["blocks"].items()}
    print("analyze_s6j: " + "; ".join(f"{b} gate-minus-on {100 * p['mean']:+.1f} pp [{100 * p['ci95'][0]:+.1f}, "
                                      f"{100 * p['ci95'][1]:+.1f}] {p['verdict']}" for b, p in v.items())
          + f" -> {root / 'analysis_s6j.json'}, {root / 'report_s6j_fragment.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
