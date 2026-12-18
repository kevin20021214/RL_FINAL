"""新增實驗 A 的靜置檢查（規格 v2 A.4 第 4 點、修改 (a)）：只開 sim，不開 VLA server、不跑任何策略。

每批 16 個條件：reset_to 設好條件後，手臂維持 reset 後的關節 target 30 步、不動作，記杯子相對 reset 位置的最大位移。
位移 > 5 mm，或 30 步內觸發 env 的終止（杯子掉落等），判為物理不可行（例如插進牆、碰到底座）。
env 與評估相同（results/m12/m12_eval.build_env）；條件的設定方式與評估相同（t1rl.rl.dsrl.reset_state）。

  scripts/env_sim.sh python -u results/ext_eval/settle_check.py <候選條件檔> <輸出.json>
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STEPS, MAX_DISP_M = 30, 0.005


def verdict(disp_m, terminated):
    return {"disp_m": float(disp_m), "terminated": bool(terminated), "feasible": bool(disp_m <= MAX_DISP_M and not terminated)}


def main(cand_path, out_path):
    spec = importlib.util.spec_from_file_location("m12_eval", ROOT / "results/m12/m12_eval.py")
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    from t1rl.app import close, heartbeat, launch

    app = launch(headless=True, expected_gap_s=900, enable_cameras=True)
    import torch

    import t1rl.envs  # noqa: F401
    from t1rl.rl.dsrl import reset_state

    cand = json.load(open(cand_path))
    conds = cand["conditions"]
    env = M.build_env(16)
    env.reset()
    dev, robot, cup, tm = env.device, env.scene["robot"], env.scene["cup"], env.termination_manager
    results = {}
    for s0 in range(0, len(conds), 16):
        batch = conds[s0: s0 + 16]
        b = len(batch)
        idx = torch.arange(b, device=dev)
        env.reset_to(reset_state(batch, dev), idx, is_relative=True)
        origin = env.scene.env_origins[:b]
        p0 = cup.data.root_pos_w[:b] - origin
        act = robot.data.joint_pos_target.clone()
        disp = torch.zeros(b, device=dev)
        term = torch.zeros(b, dtype=torch.bool, device=dev)
        for _ in range(STEPS):
            env.step(act)
            term |= tm.terminated[:b] | tm.time_outs[:b]
            disp = torch.maximum(disp, (cup.data.root_pos_w[:b] - origin - p0).norm(dim=-1))
            heartbeat(f"settle batch {s0}")
        for c, d, t in zip(batch, disp.tolist(), term.tolist()):
            results[str(c["id"])] = verdict(d, t)
    doc = {"candidates": str(cand_path), "steps": STEPS, "max_disp_m": MAX_DISP_M, "results": results,
           "infeasible": sum(not r["feasible"] for r in results.values())}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "x") as f:
        json.dump(doc, f, indent=1)
    print(f"[settle] {len(results)} conditions, infeasible {doc['infeasible']}", flush=True)
    close(app, env)


if __name__ == "__main__":
    main(*sys.argv[1:3])
