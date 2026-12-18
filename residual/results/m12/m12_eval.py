"""M12 最終評估（也是新增實驗 A 的評估核心）。放在凍結路徑 src/scripts/configs 以外，不改既有評估路徑。

用法（由 results/jobs/run_job.py 啟動，一個 process 跑一份計畫）：
  scripts/env_sim.sh python -u results/m12/m12_eval.py --plan <plan.json> --out <輸出目錄>
計畫（results/m12/build_plan.py 產生）：{"tag", "conds": {"path", "sha256"}, "vla_ckpt", "entries": [...]}，entries 依序評估：
  {"name", "kind": "dsrl"|"residual"|"sft_b"|"sft_a", "arm", "seed", "path", "sha256", "env_steps"}
評估一律呼叫凍結版（806f8a9）的 DSRL.evaluate／Residual.evaluate，和訓練中每次評估是同一份程式：
  - dsrl：讀 step_*.pt 的 actor 權重；w = actor 的平均值，沿 50 個位置重複當雜訊。
  - residual：讀 step_*.pt 的 actor 權重；方案 a 的雜訊以條件 id 播種；修正量上限照 checkpoint 的 env_steps（limit_at）。
  - sft_b：新建的 DSRL actor 輸出層全為 0，確定性輸出 w = 0，即方案 b（每個 DSRL run step 0 的評估）。
  - sft_a：新建的 residual actor 輸出層全為 0，tanh(u) = 0 時 a 與 b 逐位元相同，即方案 a（每個 residual run step 0 的評估）。
開 Isaac 之前先做凍結檢查（frozen_gate，寫 frozen_check.json）；計畫必須有 vla_ckpt_sha256。
checkpoint 讀檔規則（審查者 2026-11-08）：直接 torch.load 正式 run 的 step_*.pt（唯讀），讀前讀後都核對 sha256 與計畫相同；
不呼叫 load_latest、不在正式 run 目錄寫任何東西。每個 entry 的輸出（eval.jsonl、eval/eval_<步數>.json）寫在 <輸出目錄>/<name>/。
env 與 dsrl.make_env 相同（16 env、只在 chunk 邊界渲染）；cfg_hook 讓新增實驗 A 在建立 env 前套用畫面變化（eval_shift.py）。
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("dsrl", "residual", "sft_b", "sft_a")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def check_plan(plan):
    """計畫的格式與唯一性（CPU；開 Isaac 之前先檢查）。"""
    names = [e["name"] for e in plan["entries"]]
    if len(names) != len(set(names)):
        raise ValueError("entry 名稱重複")
    for e in plan["entries"]:
        if e["kind"] not in KINDS:
            raise ValueError(f"未知的 kind：{e['kind']}")
        if e["kind"] in ("dsrl", "residual"):
            if not Path(e["path"]).name.startswith("step_") or not e.get("sha256"):
                raise ValueError(f"{e['name']}：checkpoint 必須是 step_*.pt 並附 sha256")
    if sha256(ROOT / plan["conds"]["path"]) != plan["conds"]["sha256"]:
        raise ValueError("條件檔 sha256 不符")
    if not plan.get("vla_ckpt_sha256") or sha256(ROOT / plan["vla_ckpt"] / "model.safetensors") != plan["vla_ckpt_sha256"]:
        raise ValueError("VLA checkpoint 缺 sha256 或 sha256 不符")  # 必改 (a)；B 用來評估微調後的 SFT
    return plan


def frozen_gate(plan, out_dir):
    """必改 (a)（審查者 2026-11-09）：開 Isaac 之前核對程式凍結（src/scripts/configs 乾淨且等於 docs/code_freeze.json 的
    dsrl；計畫有 residual 時也核對 residual）與凍結資料（frozen.check）。結果寫進 <輸出目錄>/frozen_check.json，不通過就結束。"""
    sys.path.insert(0, str(ROOT / "src"))
    from t1rl import frozen

    kinds = ["dsrl"] + (["residual"] if any(e["kind"] in ("residual", "sft_a") for e in plan["entries"]) else [])
    res = {"time": time.time(), "code": {}, "head": None}
    for kind in kinds:
        try:
            res["head"] = frozen.require_code(kind, None, "m12_eval")
            res["code"][kind] = "ok"
        except SystemExit as exc:  # require_code 不通過時 sys.exit
            res["code"][kind] = str(exc)
    res["frozen_data_mismatch"] = frozen.check()
    res["ok"] = all(v == "ok" for v in res["code"].values()) and not res["frozen_data_mismatch"]
    (out_dir / "frozen_check.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    if not res["ok"]:
        raise SystemExit(f"凍結檢查不通過：{res}")
    return res


def read_actor(entry, map_location):
    """唯讀載入 step_*.pt：讀前讀後 sha256 都要等於計畫值；回傳 (actor state_dict, env_steps)。"""
    path = ROOT / entry["path"]  # 相對 ROOT；絕對路徑不變
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"{path} sha256 與計畫不符")
    import torch

    with open(path, "rb") as f:  # 只用讀取模式開檔
        state = torch.load(f, map_location=map_location, weights_only=False)
    if sha256(path) != entry["sha256"]:
        raise ValueError(f"{path} 在讀取期間改變")
    steps = state["counters"]["env_steps"]
    if entry.get("env_steps") is not None and steps != entry["env_steps"]:
        raise ValueError(f"{path} counter {steps} ≠ 計畫 {entry['env_steps']}")
    return state["actor"], steps


def build_env(n_env, seed=0, cfg_hook=None):
    """與 t1rl.rl.dsrl.make_env 相同的設定；cfg_hook(cfg) 在建立 env 之前呼叫（M12 不用）。"""
    import gymnasium as gym
    import t1rl.envs.t1_env_cfg as envcfg

    cfg = envcfg.T1EnvCfg()
    cfg.scene.num_envs, cfg.seed = n_env, seed
    cfg.observations.rgb_camera = None
    cfg.sim.render_interval = 10 ** 6
    cfg.num_rerenders_on_reset = 0
    if cfg_hook is not None:
        cfg_hook(cfg)
    return gym.make("T1-SO101-RL-v0", cfg=cfg).unwrapped


def make_policy(entry, env, client, out_dir, dev):
    from t1rl.rl.dsrl import DSRL
    from t1rl.rl.residual import Residual

    run_dir = str(out_dir / entry["name"])
    cls = DSRL if entry["kind"] in ("dsrl", "sft_b") else Residual
    x = cls(env, client, entry["arm"], entry["seed"], run_dir, device=dev)
    if entry["kind"] in ("dsrl", "residual"):
        actor, steps = read_actor(entry, dev)
        x.sac.actor.load_state_dict(actor)
        x.c["env_steps"] = steps
    else:
        assert x.c["env_steps"] == 0
    return x


def evaluate_plan(plan, out_dir, cfg_hook=None, n_env=16):
    from t1rl.app import close, heartbeat, launch

    app = launch(headless=True, expected_gap_s=900, enable_cameras=True)
    import torch

    import t1rl.envs  # noqa: F401
    from t1rl.data import conditions as C
    import t1rl.envs.t1_env_cfg as envcfg
    from t1rl.rl.vla_client import VLAClient

    C.check_ranges_match_cfg(envcfg)
    conds = json.load(open(ROOT / plan["conds"]["path"]))["conditions"]
    env = build_env(n_env, cfg_hook=cfg_hook)
    heartbeat("env built")
    dev = env.device
    client = VLAClient(str(ROOT / plan["vla_ckpt"]), str(out_dir / "vla_server.log"))
    summary = out_dir / "summary.jsonl"
    for k, entry in enumerate(plan["entries"]):
        t0 = time.time()
        x = make_policy(entry, env, client, out_dir, dev)
        obs, _ = env.reset()
        x._reset_all(obs)
        s = x.evaluate(conds, f"{plan['tag']}:{entry['name']}")
        row = {"order": k, **{f: entry.get(f) for f in ("name", "kind", "arm", "seed", "path", "sha256")},
               "env_steps": x.c["env_steps"], "success_strict": s["success_strict"], "n": s["n"],
               "termination_mismatch": s["termination_mismatch"], "wall_s": time.time() - t0}
        with summary.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[m12] {k + 1}/{len(plan['entries'])} {entry['name']} strict {s['success_strict']:.2f}", flush=True)
        heartbeat(f"entry {k} {entry['name']} done")  # 必改 (b)；evaluate 內每一步也有 heartbeat（dsrl.py 第 346 行、residual.py 第 273 行）
        del x
        torch.cuda.empty_cache()
    client.close()
    close(app, env)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    plan = check_plan(json.load(open(a.plan)))
    out = ROOT / a.out
    out.mkdir(parents=True)  # 已存在就失敗：不覆寫評估輸出
    (out / "plan.json").write_text(json.dumps({**plan, "plan_sha256": sha256(a.plan)}, indent=1))
    frozen_gate(plan, out)
    evaluate_plan(plan, out)


if __name__ == "__main__":
    sys.exit(main())
