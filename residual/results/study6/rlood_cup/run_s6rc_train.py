"""Study 6 RL-unseen cup positions, training (DESIGN_rlood_cup_20261217.md section 2). The two existing joint-model recipes with
ONE change of the training distribution, cup_x uniform (0.83, 1.05) -> (0.91, 1.05) (the far zone, cells 3-9):
  Ao1000h_s<k>  = A1000h_s<k>  (results/study6/highwall_train/run_s6h_train.patch_a1000: residual always on after 100k)
  ALo1000h_s<k> = AL1000h_s<k> (results/study6/joint_whengate/run_s6wg_train.patch(smoke, "L"): the teammate's DCP-LCB beta 0.5
                  training gate, target critic, coverage 0.20, hand-over 100,000 / smoke 5,120)
  k = 1-5; smoke Ao1000h_s0 / ALo1000h_s0 (10,240 steps).
How (in memory, this process only, before the frozen main runs; nothing on disk is edited):
  - f5b_env.F5B["cup_x"] = (0.91, 1.05) in place (the frozen runners hold the same dict; make_env_f5b reads it at every
    reset build, config() records it, check_s4b3.resets checks it);
  - Ao: patch_a1000(), then RUN_ROOT -> runs/study6/rlood_cup/train[_smoke], parse() accepts Ao1000h_s<k> (frozen arm A900);
  - ALo: run_s6wg_train.NAME_RE -> A(L)o1000h_s(\\d) and run_s6wg_train.RUN_ROOT -> ours before run_s6wg_train.patch(smoke,
    "L"), so its parse(), its config check (arm_of(name) == "L") and its run folder take the new names; WhenGateM6 unchanged;
  - CODE += this file + the design (code_sha256 in config.yaml); config key cup_far_train.
The dev evaluations every 50,000 steps stay on f5b_dev_n120 (all 10 cells; monitoring only). Same CLI as the frozen runner
(incl. --config_only). One patch per process (an Ao patch after an ALo patch is refused).
usage (repo root, via run_s6rc_train_shared.sh): <lerobot_so101 python> results/study6/common/run_gpu_s6_shared.py s6rc_<NAME> \
    -- scripts/env_sim.sh python results/study6/rlood_cup/run_s6rc_train.py --name <NAME> \
    --run_dir runs/study6/rlood_cup/train/<NAME> --kit cache/kit_s6rc_<NAME> [--smoke --total 10240]
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

sys.path.insert(0, str(ROOT / "results/study6/joint_whengate"))
import run_s6wg_train as W  # noqa: E402  (imports run_s6h_train as W.H)

H = W.H
D_REL = "results/study6/rlood_cup"
DESIGN = f"{D_REL}/DESIGN_rlood_cup_20261217.md"
RUN_ROOT = {False: "runs/study6/rlood_cup/train", True: "runs/study6/rlood_cup/train_smoke"}
CODE = [f"{D_REL}/run_s6rc_train.py", DESIGN]
NAME_RE = r"A(L?)o1000h_s(\d)"
CUP_ALL, CUP_FAR = (0.83, 1.05), (0.91, 1.05)
CUP_FAR_CFG = {"cup_x": list(CUP_FAR), "zone": "outer (cells 3-9)", "dev_evaluation": "f5b_dev_n120 (all cells), unchanged"}


def gated(name: str) -> bool:
    m = re.fullmatch(NAME_RE, name)
    if not m:
        raise ValueError(f"not an rlood_cup run name: {name!r}")
    return m[1] == "L"


def patch(smoke: bool, name: str):
    if gated(name):
        W.NAME_RE, W.RUN_ROOT = r"A(L)o1000h_s(\d)", RUN_ROOT
        S = W.patch(smoke, "L")
    else:
        S = H.patch_a1000()
        assert not isinstance(S.V1, W.V1Proxy), "an ALo patch is already in this process"
        S.RUN_ROOT = RUN_ROOT
        S.parse = H._parser(S, r"Ao1000h_s(\d)", "A900")
    import f5b_env

    assert S.F5B is f5b_env.F5B and f5b_env.F5B["cup_x"] in (CUP_ALL, CUP_FAR), f5b_env.F5B
    f5b_env.F5B["cup_x"] = CUP_FAR
    if CODE[0] not in S.CODE:
        S.CODE = S.CODE + CODE
        cfg = S.config
        S.config = lambda *a, **k: {**cfg(*a, **k), "cup_far_train": CUP_FAR_CFG}
    return S


if __name__ == "__main__":
    argv = sys.argv[1:]
    patch("--smoke" in argv, argv[argv.index("--name") + 1]).main(argv)
