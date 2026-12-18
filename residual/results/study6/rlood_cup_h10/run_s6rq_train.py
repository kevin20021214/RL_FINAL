"""Study 6 far-cup training on 10 cm walls, 10 cm evaluation: training (DESIGN_rlood_cup_h10_20261218.md section 2).
Three existing joint-model recipes with TWO changes of the training distribution, in memory only:
  wall_height (0.04, 0.20) -> (0.10, 0.10)   the mechanism of results/study6/joint_wall18/run_s6w_train.py (18 cm there)
  cup_x       (0.83, 1.05) -> (0.91, 1.05)   far cups only (cells 3-9), as results/study6/rlood_cup/run_s6rc_train.py
  Aq1000h_s<k>  = A1000h_s<k>  (run_s6h_train.patch_a1000: progressive, residual always on after 100,000 steps)
  ALq1000h_s<k> = AL1000h_s<k> (run_s6wg_train.patch(smoke, "L"): teammate DCP-LCB beta 0.5 training gate)
  AFq1000h_s<k> = AF1000h_s<k> (run_s6wg_train.patch(smoke, "F"): teammate QADV-floor training gate)
  k = 1-5; smoke Aq1000h_s0 / ALq1000h_s0 / AFq1000h_s0 (10,240 steps; gated arms hand over at 5,120).
How (this process only; nothing on disk is edited):
  - Aq: patch_a1000(), RUN_ROOT -> runs/study6/rlood_cup_h10/train[_smoke], parse() accepts Aq1000h_s<k> (frozen arm A900);
  - ALq / AFq: run_s6wg_train.NAME_RE -> A([LF])q1000h_s(\\d) and run_s6wg_train.RUN_ROOT -> ours before
    run_s6wg_train.patch(smoke, arm), so its parse, its config check (arm_of(name) == arm) and its run folder take the new
    names; WhenGateM6 unchanged;
  - then f5b_env.F5B["wall_height"] = (0.10, 0.10) and F5B["cup_x"] = (0.91, 1.05) in place (the frozen runner, make_env_f5b
    and check_s4b3.resets hold the same dict and read it at call time; config() records it under training_conditions.f5b).
    The frozen reset draws uniform(0.10, 0.10) = 0.10 for every reset (as joint_wall18). run_s6h_train._common refuses a wall
    height it did not set, so a second patch in the same process first puts its 0.20 range back (then 0.10 again);
  - CODE += this file + the design (code_sha256 in config.yaml); config keys wall10_train: true (as wall18_train of joint_wall18;
    highwall_train: true of patch_a1000 stays, as there) and cup_far_train (the s6rc value).
Seeds as the frozen runner derives them from k: seed = env_seed = k (run_s6a_train.main / config, make_env_f5b(16, k), runner
seed k); gate_rng = default_rng([k, 5]) (results/study3/m5/dsrl_x.py line 84). The dev evaluations every 50,000 steps stay on
f5b_dev_n120 (walls 4-14 cm, all cells; health signal only). Same CLI as the frozen runner (incl. --config_only).
usage (repo root, via run_s6rq_train_shared.sh): <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py s6rq_<NAME> \
    -- scripts/env_sim.sh python results/study6/rlood_cup_h10/run_s6rq_train.py --name <NAME> \
    --run_dir runs/study6/rlood_cup_h10/train/<NAME> --kit cache/kit_s6rq_<NAME> [--smoke --total 10240]
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

sys.path.insert(0, str(ROOT / "results/study6/rlood_cup"))
import run_s6rc_train as RC  # noqa: E402  (imports run_s6wg_train as RC.W, run_s6h_train as RC.H)

W, H = RC.W, RC.H
D_REL = "results/study6/rlood_cup_h10"
DESIGN = f"{D_REL}/DESIGN_rlood_cup_h10_20261218.md"
RUN_ROOT = {False: "runs/study6/rlood_cup_h10/train", True: "runs/study6/rlood_cup_h10/train_smoke"}
CODE = [f"{D_REL}/run_s6rq_train.py", DESIGN]
NAME_RE = r"A(|L|F)q1000h_s(\d)"
CUP_ALL, CUP_FAR, CUP_FAR_CFG = RC.CUP_ALL, RC.CUP_FAR, RC.CUP_FAR_CFG
WALL10 = (0.10, 0.10)  # fixed 10 cm wall, set as joint_wall18/run_s6w_train sets its WALL18


def arm_of(name: str) -> str:
    """'' (progressive), 'L' (DCP-LCB) or 'F' (QADV-floor)."""
    m = re.fullmatch(NAME_RE, name)
    if not m:
        raise ValueError(f"not an rlood_cup_h10 run name: {name!r}")
    return m[1]


def patch(smoke: bool, name: str):
    arm = arm_of(name)
    f5b = sys.modules.get("f5b_env")  # importable only after the first frozen patch has set sys.path
    if f5b is not None and f5b.F5B["wall_height"] == WALL10:
        f5b.F5B["wall_height"] = H.WALL_NEW  # run_s6h_train._common accepts only its own ranges
    if arm:
        W.NAME_RE, W.RUN_ROOT = r"A([LF])q1000h_s(\d)", RUN_ROOT
        S = W.patch(smoke, arm)
    else:
        S = H.patch_a1000()
        assert not isinstance(S.V1, W.V1Proxy), "a gated patch is already in this process"
        S.RUN_ROOT = RUN_ROOT
        S.parse = H._parser(S, r"Aq1000h_s(\d)", "A900")
    import f5b_env

    assert S.F5B is f5b_env.F5B and f5b_env.F5B["wall_height"] == H.WALL_NEW and f5b_env.F5B["cup_x"] in (CUP_ALL, CUP_FAR)
    f5b_env.F5B["wall_height"], f5b_env.F5B["cup_x"] = WALL10, CUP_FAR
    if CODE[0] not in S.CODE:
        S.CODE = S.CODE + CODE
        cfg = S.config
        S.config = lambda *a, **k: {**cfg(*a, **k), "wall10_train": True, "cup_far_train": CUP_FAR_CFG}
    return S


if __name__ == "__main__":
    argv = sys.argv[1:]
    patch("--smoke" in argv, argv[argv.index("--name") + 1]).main(argv)
