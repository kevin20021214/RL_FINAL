"""Simulator checks for bench_bin1 (no policy). usage (residual/): scripts/gpu_isolate.sh <gpu> scripts/env_sim.sh python results/bench_bin1/sim_check.py <mode> <out dir>
  settle   hold the initial pose 45 steps from the official layout heights (the official 1.5 s hold) -> settled.json (object height and tilt, bin height, arm)
  replay   the 16 demonstrations of demos16.npz open loop from their own layouts: success per object, recorded vs simulated frames
  speed    env steps per second with random arm motion, and render time per chunk
"""
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "study3/m1_screen"))
import screen_m1 as M  # noqa: E402
from bin1_common import fresh_kit  # noqa: E402

mode, out = sys.argv[1], Path(sys.argv[2])


def main():
    import cv2
    import numpy as np
    import torch

    import bin1_env as E
    from bin1_conds import sample
    from bin1_common import HOLD_STEPS, N_ENV, OBJECTS
    from bin1_units import lerobot_to_sim
    from t1rl.app import heartbeat
    import random

    global env
    env = E.make_env(N_ENV, 0, raw_layout=mode != "speed")
    dev = env.device
    robot, obj, bin_ = env.scene["robot"], env.scene["object_1"], env.scene["plastic_bin"]
    T = E.as_torch
    print("joints", robot.joint_names, "bodies", robot.body_names, flush=True)
    masses = T(obj.data.body_mass if hasattr(obj.data, "body_mass") else obj.data.default_mass).flatten().tolist()
    print("object masses (must differ per env)", [round(m, 4) for m in masses], flush=True)

    base = T(robot.data.root_pos_w) - env.scene.env_origins
    print("robot base minus env origin: spread mm", (1000 * (base - base[0]).abs().amax(0)).tolist(), "pos", base[0].tolist(), flush=True)

    def frames():
        for _ in range(3):
            env.sim.render()
        return [T(env.scene[c].data.output["rgb"]).cpu().numpy()[..., :3] for c in ("wrist_camera", "table_camera")]

    def hold(n, target):
        for _ in range(n):
            env.step(target)

    default = T(robot.data.default_joint_pos).clone()
    if mode == "settle":
        rng = random.Random(0)
        res = []
        for rep in range(4):
            conds = [{"id": i, **sample(i, rng)} for i in range(N_ENV)]
            env.reset_to(conds)
            hold(HOLD_STEPS, default)
            p, q = T(obj.data.root_pos_w) - env.scene.env_origins, T(obj.data.root_quat_w)
            yaw = torch.stack([E.rpy_quat((0, 0, c["obj_yaw"]), dev) for c in conds])
            tilt = torch.stack(E.unbind_wxyz(E.math_utils.quat_mul(E.math_utils.quat_inv(yaw), q)), 1)
            drift = (p[:, :2] - torch.tensor([c["obj_pos"][:2] for c in conds], device=dev)).norm(dim=1)
            res.append((p[:, 2].cpu(), tilt.cpu(), (T(bin_.data.root_pos_w) - env.scene.env_origins)[:, 2].cpu(), T(robot.data.joint_pos).cpu(), drift.cpu(),
                        T(obj.data.root_lin_vel_w).norm(dim=1).cpu()))
            heartbeat(f"settle {rep}")
        z, tilt, bz, rq, drift, v = (torch.stack([r[k] for r in res]) for k in range(6))
        tilt = tilt * tilt[..., :1].sign()
        for i, n in enumerate(OBJECTS):
            ang = torch.rad2deg(2 * torch.acos(tilt[:, i, 0].clamp(-1, 1)))
            print(f"{n:20s} z {z[:, i].numpy().round(4)} tilt deg {ang.numpy().round(2)} drift mm {(1000 * drift[:, i]).numpy().round(1)} speed {v[:, i].numpy().round(4)}")
        mid = tilt.median(0).values
        s = {"obj_z": z.median(0).values.tolist(), "obj_tilt_wxyz": (mid / mid.norm(dim=1, keepdim=True)).tolist(), "bin_z": float(bz.median()),
             "robot_q": rq.flatten(0, 1).median(0).values.tolist(), "objects": OBJECTS, "hold_steps": HOLD_STEPS}
        print("bin z", float(bz.min()), float(bz.max()), "arm sag deg", torch.rad2deg(rq[0, 0] - default[0].cpu()).numpy().round(3))
        (out / "settled.json").write_text(json.dumps(s, indent=1) + "\n")
    elif mode == "replay":
        d = np.load(HERE / "demos16.npz")
        info = json.loads(str(d["info"]))
        env.reset_to(info)
        act = [lerobot_to_sim(d[f"action_{i}"]) for i in range(N_ENV)]
        st = [lerobot_to_sim(d[f"state_{i}"]) for i in range(N_ENV)]
        hold(HOLD_STEPS, default)
        res, done = [{"object": o, "outcome": "running", "legacy": False} for o in OBJECTS], [False] * N_ENV
        err = [[] for _ in range(N_ENV)]
        want = {}
        for i in range(N_ENV):
            for k, f in enumerate(info[i]["frames"]):
                want.setdefault(f, []).append((i, k))
        tm = env.termination_manager
        for t in range(max(len(a) for a in act) + 160):
            if t in want:
                im = frames()
                for i, k in want[t]:
                    if not done[i]:
                        cell = np.concatenate([np.concatenate([d[f"img_{i}"][k][c], im[c][i]], 1) for c in (0, 1)], 0)
                        cv2.imwrite(str(out / f"cmp_{i:02d}_{k}.jpg"), cell[..., ::-1])
            q = T(robot.data.joint_pos).cpu().numpy()
            for i in range(N_ENV):
                if not done[i] and t < len(st[i]):
                    err[i].append(np.abs(q[i] - st[i][t]))
            env.step(torch.tensor(np.stack([a[min(t, len(a) - 1)] for a in act]), device=dev))
            s, f, to = (tm.get_term(k).cpu().numpy() for k in ("strict_success", "cup_fell", "time_out"))
            ok, stage = tm.get_term_cfg("strict_success").func.last_ok.cpu().numpy(), tm.get_term_cfg("strict_success").func.last_stage.cpu().numpy()
            for i in range(N_ENV):
                if not done[i]:
                    res[i]["legacy"] |= bool(ok[i])
                    res[i]["max_stage"] = max(res[i].get("max_stage", 0), int(stage[i]))
                    if s[i] or f[i] or to[i]:
                        done[i], res[i]["outcome"], res[i]["t"] = True, "strict" if s[i] else "fail" if f[i] else "timeout", t + 1
            heartbeat(f"replay {t}")
            if all(done):
                break
        for i, r in enumerate(res):
            r.update(demo_len=info[i]["length"], track_deg=np.rad2deg(np.mean(err[i], 0)).round(2).tolist())
            print(r, flush=True)
        (out / "replay.json").write_text(json.dumps(res, indent=1))
        print("strict", sum(r["outcome"] == "strict" for r in res), "legacy", sum(r["legacy"] for r in res), "of 16")
    else:
        env.reset()
        im = frames()
        for c in (0, 1):
            cv2.imwrite(str(out / f"grid_{c}.jpg"), np.concatenate([np.concatenate(im[c][r * 4: r * 4 + 4], 1) for r in range(4)], 0)[::2, ::2, ::-1])
        g, t_r, t0 = torch.Generator(device=dev).manual_seed(0), 0.0, time.time()
        base = T(robot.data.joint_pos).clone()
        for c in range(40):
            tgt = base + 0.4 * (torch.rand(base.shape, generator=g, device=dev) - 0.5) + torch.tensor([0, 0.6, -0.5, 0, 0, 0.5], device=dev)
            for _ in range(16):
                env.step(tgt)
            t1 = time.time()
            env.sim.render()
            [T(env.scene[k].data.output["rgb"]).cpu() for k in ("wrist_camera", "table_camera")]
            t_r += time.time() - t1
            heartbeat(f"speed {c}")
        dt = time.time() - t0
        print(f"speed: {40 * 16 * N_ENV / dt:.0f} env steps/s with one render per chunk; render {1000 * t_r / 40:.0f} ms per chunk; "
              f"physics only {40 * 16 * N_ENV / (dt - t_r):.0f} env steps/s", flush=True)
    import subprocess
    print("gpu MiB", subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.split("\n"))


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    M.KIT_ROOT = fresh_kit(f"check_{mode}")
    env = sim = None
    code = 1
    try:
        sim = M.launch()
        main()
        code = 0
        print("SIM_CHECK_OK", flush=True)
    except BaseException:
        traceback.print_exc()
    finally:
        M.shutdown(sim, env, None, code)
