#!/usr/bin/env python3
"""Publish the current-runtime Progressive retrain and GPU-6 evaluation results."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "docs/figures/primary_gate_comparison/training_summary.json"
EVAL_DIR = ROOT / "docs/figures/primary_gate_comparison_progressive_current_gpu6"
EVAL = EVAL_DIR / "evaluation_gate_summary.json"
OLD_EVAL = ROOT / "docs/figures/primary_gate_comparison_gpu4_repeat1/evaluation_gate_summary.json"
RESULTS = ROOT / "RESULTS.md"
STATUS = ROOT / "run_state/progressive_current_eval_finalize.status.json"
GROUP = "RONLY-R0"
GATES = ("always", "target_qadv_000", "target_lcb_b050")
GATE_NAMES = {
    "always": "Always",
    "target_qadv_000": "Target-QADV > 0",
    "target_lcb_b050": "Target-LCB beta=0.5 > 0",
}


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def pm(cell: dict, key: str) -> str:
    return f"{pct(cell[key]['mean'])} ± {pct(cell[key]['sample_sd'])}"


def validate() -> tuple[dict, dict, dict]:
    train = json.loads(TRAIN.read_text())
    evaluation = json.loads(EVAL.read_text())
    old = json.loads(OLD_EVAL.read_text())
    runs = [row for row in evaluation["runs"] if row["source_group"] == GROUP]
    expected = {(seed, gate) for seed in range(1, 6) for gate in GATES}
    got = {(int(row["seed"]), row["evaluation_gate"]) for row in runs}
    if got != expected:
        raise ValueError(f"Progressive evaluation matrix mismatch: missing={expected-got} extra={got-expected}")
    if any(row["n"] != 120 or row["termination_mismatch"] != 0 for row in runs):
        raise ValueError("invalid Progressive evaluation cell")
    if any("primary_gate_eval_1m_progressive_current_gpu6_repeat1" not in row["run_dir"] for row in runs):
        raise ValueError("Progressive summary did not use the GPU-6 replacement namespace")
    train_runs = [row for row in train["runs"] if row["group"] == GROUP]
    if len(train_runs) != 5:
        raise ValueError("training summary does not contain five Progressive seeds")
    for row in train_runs:
        seed = int(row["seed"])
        if seed <= 3 and "current_retrain_20261209_gpu7" not in row["run_dir"]:
            raise ValueError(f"seed {seed} did not use the replacement training run")
    return train, evaluation, old


def main() -> None:
    train, evaluation, old = validate()
    t = train["groups"][GROUP]
    e = evaluation["groups"][GROUP]
    old_e = old["groups"][GROUP]
    eval_runs = [row for row in evaluation["runs"] if row["source_group"] == GROUP]
    train_runs = sorted((row for row in train["runs"] if row["group"] == GROUP), key=lambda row: row["seed"])

    native = [float(row["final_success"]) for row in train_runs]
    by_gate = {
        gate: sorted((row for row in eval_runs if row["evaluation_gate"] == gate), key=lambda row: row["seed"])
        for gate in GATES
    }
    always = [float(row["success_strict"]) for row in by_gate["always"]]
    native_delta = [a - n for a, n in zip(always, native)]

    training_row_top = (
        f"| Progressive baseline | 5 | {pm(t, 'final_success')} | {pm(t, 'auc_0_1m')} | 100.0% |"
    )
    training_row_detail = (
        f"| Progressive baseline | 5 | {pm(t, 'final_success')} | {pm(t, 'auc_0_1m')} | "
        f"{pm(t, 'best_success')} | {pm(t, 'native_final_eval_on')} |"
    )

    gate_cells = []
    for gate in GATES:
        cell = e[gate]
        gate_cells.append(f"{pm(cell, 'success')} / on {pm(cell, 'gate_on')}")
    q_delta = e["target_qadv_000"]["paired_success_delta_vs_always"]
    l_delta = e["target_lcb_b050"]["paired_success_delta_vs_always"]
    old_always = old_e["always"]["success"]["mean"]

    section = f"""### 4.11 Progressive seeds 1–3 current-runtime replacement baseline（completed）

為檢驗 4.10 的 runtime/protocol 診斷，Progressive seeds 1–3 使用 current `env_isaaclab` 與同一份現行 code
從零重訓；不是從舊 checkpoint resume。三個 runs 都完成 1,000,192 steps、21 次 native evaluations、
`nonfinite=0`、termination mismatch 0。Seeds 4–5 沿用相同 current-runtime provenance 的既有 runs。

| Metric | Mean ± SD | Per seed 1–5 |
|---|---:|---:|
| Native 1M final | {pm(t, 'final_success')} | {', '.join(pct(x) for x in native)} |
| 0–1M AUC | {pm(t, 'auc_0_1m')} | {', '.join(pct(float(row['auc_0_1m'])) for row in train_runs)} |
| Best dev | {pm(t, 'best_success')} | {', '.join(pct(float(row['best_success'])) for row in train_runs)} |

相較舊 seeds 1–3，replacement native finals 從 `[75.8, 75.0, 81.7]%` 變為
`[{', '.join(f'{100*x:.1f}' for x in native[:3])}]%`。更新後五 seed Progressive final 為
**{pm(t, 'final_success')}**，AUC 為 **{pm(t, 'auc_0_1m')}**。

![Updated paired primary training curves](docs/figures/primary_gate_comparison/training_comparison_1m_5seeds.png)

- Training queue log：[`progressive_retrain_1m_s1_s3_gpu7_20261209_110149.log`](run_state/progressive_retrain_1m_s1_s3_gpu7_20261209_110149.log)
- Replacement namespace：`RONLY-R0_s{{1,2,3}}_current_retrain_20261209_gpu7_a1`

### 4.12 Current-runtime Progressive GPU 6 cross-gate evaluation

五個 Progressive policies 在同一 GPU 6 batch 重新跑 120 conditions × 三種 deployment gates；seeds 1–3 使用
replacement checkpoints，seeds 4–5 也重新評估。所有 15/15 cells complete、step 1,000,192、termination
mismatch 0。數值為 strict success / residual on-rate（5 seeds mean ± sample SD）：

| Trained policy | Always | Target-QADV > 0 | Target-LCB beta=0.5 > 0 |
|---|---:|---:|---:|
| Progressive current-runtime | {' | '.join(gate_cells)} |

| Deployment contrast vs Always | Mean paired difference | Per seed 1–5 |
|---|---:|---:|
| Target-QADV > 0 | {100*sum(q_delta)/len(q_delta):+.1f} pp | {', '.join(f'{100*x:+.1f}' for x in q_delta)} pp |
| Target-LCB beta=0.5 > 0 | {100*sum(l_delta)/len(l_delta):+.1f} pp | {', '.join(f'{100*x:+.1f}' for x in l_delta)} pp |

Replacement Progressive 的 GPU 6 Always 逐 seed為 `[{', '.join(f'{100*x:.1f}' for x in always)}]%`，相對各自
native final 的差為 `[{', '.join(f'{100*x:+.1f}' for x in native_delta)}] pp`。舊-runtime Progressive 在 GPU 4
Always mean 是 {pct(old_always)}；current replacement mean 是 {pct(e['always']['success']['mean'])}。這個比較仍
同時跨 GPU 4→6，最可靠的 deployment 結論是同一 GPU 6 batch 內的 paired gate contrast，而不是跨裝置 absolute delta。

Combined comparison 中，QADV-floor 與 DCP-LCB 沿用已驗證的 GPU 4 canonical cells；只有 Progressive row 來自本次
GPU 6 replacement evaluation，machine-readable `run_dir` 保留每個 cell 的來源。

![Current Progressive plus canonical critic-gate comparison](docs/figures/primary_gate_comparison_progressive_current_gpu6/evaluation_gate_comparison_1m_5seeds.png)

- Evaluation runs：[`primary_gate_eval_1m_progressive_current_gpu6_repeat1/`](residual/runs/study3/primary_gate_eval_1m_progressive_current_gpu6_repeat1/)
- Combined summary：[`primary_gate_comparison_progressive_current_gpu6/`](docs/figures/primary_gate_comparison_progressive_current_gpu6/)
- Queue log：[`primary_gate_eval_1m_5seeds_gpu6_20261209_201926.log`](run_state/primary_gate_eval_1m_5seeds_gpu6_20261209_201926.log)
"""

    content = RESULTS.read_text()
    lines = content.splitlines()
    top_count = detail_count = 0
    for index, line in enumerate(lines):
        if not line.startswith("| Progressive baseline | 5 |"):
            continue
        if line.count("|") == 6:
            lines[index] = training_row_top
            top_count += 1
        elif line.count("|") == 7:
            lines[index] = training_row_detail
            detail_count += 1
    if top_count != 1 or detail_count != 1:
        raise ValueError(f"unexpected Progressive table rows: top={top_count} detail={detail_count}")
    content = "\n".join(lines) + "\n"
    content, count = re.subn(r"### 4\.11 .*?(?=\n## 5\.)", section.rstrip() + "\n", content,
                             count=1, flags=re.DOTALL)
    if count != 1:
        raise ValueError("could not replace RESULTS section 4.11")

    start, end = "<!-- PRIMARY_PIPELINE_STATUS_START -->", "<!-- PRIMARY_PIPELINE_STATUS_END -->"
    before, rest = content.split(start, 1)
    _, after = rest.split(end, 1)
    status_text = (
        "狀態：Progressive seeds 1–3 current-runtime fresh 1M replacement training 與 GPU 6 五 seed cross-gate "
        "re-evaluation 均已完成；training curves、combined evaluation figure 與 RESULTS 已更新。QADV-floor／"
        "DCP-LCB evaluation cells 沿用 GPU 4 canonical audit，來源保留於 machine-readable summary。"
    )
    content = before + start + status_text + end + after

    artifact = "| Progressive current GPU 6 evaluation | [`primary_gate_comparison_progressive_current_gpu6/`](docs/figures/primary_gate_comparison_progressive_current_gpu6/) |"
    if artifact not in content:
        anchor = "| Primary GPU 4 evaluation repeat | [`primary_gate_comparison_gpu4_repeat1/`](docs/figures/primary_gate_comparison_gpu4_repeat1/) |"
        content = content.replace(anchor, anchor + "\n" + artifact, 1)
    integrity = ("- Progressive current replacement：seeds 1–3 fresh 1M training complete；GPU 6 cross-gate "
                 "15/15 cells complete、120 conditions、termination mismatch 0。")
    if integrity not in content:
        content = content.replace("- Smoke-only runs只驗證 branch coverage，不計為 formal replicate。",
                                  integrity + "\n- Smoke-only runs只驗證 branch coverage，不計為 formal replicate。", 1)

    tmp = RESULTS.with_suffix(".md.tmp")
    tmp.write_text(content)
    tmp.replace(RESULTS)
    STATUS.write_text(json.dumps({"stopped": "complete", "updated_at": time.time(),
                                  "training_summary": str(TRAIN), "evaluation_summary": str(EVAL)}, indent=2) + "\n")
    print(f"updated {RESULTS} with current Progressive training and evaluation results")


if __name__ == "__main__":
    main()
