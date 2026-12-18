"""Study 6 high-wall training (DESIGN_highwall_train_20261211.md): the frozen runners, unchanged on disk, with ONE change of
the training distribution, wall height (0.04, 0.14) -> (0.04, 0.20), and the new names / output folders / source runs.

  A1000h_s1..5                       -> results/study6/train_a900/run_s6a_train.py   (= A900_s1..5 with total 1,000,000
                                        steps, spec section 8; all model checkpoints are kept, 600k / 900k / 1,000k used)
  S1h / Wh / Ch / Dh / Dlcb05h_s1..5 -> results/study5/phase2_train/run_s5p2.py      (= S1 / W / C / D / Dlcb05)
  smoke: A1000h_s0 (10,240 steps), S1h_s0, Wh_s0, Ch_s0, Dh_s0, Dlcb05h_s0 (the frozen runners' smoke rules)

How (patched in memory, in this process only, before the frozen main runs):
  - f5b_env.F5B["wall_height"] = (0.04, 0.20) in place. The frozen runners hold the same dict object (run_s4g2.py
    `from f5b_env import F5B`), make_env_f5b reads it at call time, config() records it, check_s4b3.resets checks it.
  - parse() accepts the new names (<arm>h_s<k>, A1000h -> frozen arm A900) and returns the frozen arm, so every arm rule
    stays the frozen one; A1000h only: ARMS["A900"]["total"] = 1,000,000 (a new ARMS dict; total is only the stop step).
  - RUN_ROOT -> runs/study6/highwall_train[_smoke]; run_s5p2.expected_source_rel -> runs/study6/highwall_train[_smoke]/
    S1h_s<k> / Wh_s<k> for EVERY seed (studies 4/5 read s1..3 from runs/study4/gate2).
  - CODE += this file + the design (code_sha256 in config.yaml); config() adds highwall_train: true.
Same CLI as the frozen runners (incl. --config_only). Installs s6_guard first.
usage (repo root, via run_s6h_train.sh): <lerobot_so101 python> results/study6/common/run_gpu_s6.py s6h_<NAME> -- \
    scripts/env_sim.sh python results/study6/highwall_train/run_s6h_train.py --name <NAME> \
    --run_dir runs/study6/highwall_train/<NAME> --kit cache/kit_s6h_<NAME> [--stage1_run <dir>] [--fork_run <dir>]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import re  # noqa: E402

D_REL = "results/study6/highwall_train"
DESIGN = f"{D_REL}/DESIGN_highwall_train_20261211.md"
WALL_OLD, WALL_NEW = (0.04, 0.14), (0.04, 0.20)
RUN_ROOT = {False: "runs/study6/highwall_train", True: "runs/study6/highwall_train_smoke"}
CODE = [f"{D_REL}/run_s6h_train.py", DESIGN]
SEEDS = (1, 2, 3, 4, 5)
A1000_TOTAL = 1000000


def _common(S):
    import f5b_env

    assert S.F5B is f5b_env.F5B and f5b_env.F5B["wall_height"] in (WALL_OLD, WALL_NEW), f5b_env.F5B
    f5b_env.F5B["wall_height"] = WALL_NEW
    S.RUN_ROOT = RUN_ROOT
    if CODE[0] not in S.CODE:
        S.CODE = S.CODE + CODE
        cfg = S.config
        S.config = lambda *a, **k: {**cfg(*a, **k), "highwall_train": True}


def _parser(S, pattern, arm=None):
    def parse(name, smoke=False):
        m = re.fullmatch(pattern, name)
        if not m or int(m[m.lastindex]) not in ((0,) if smoke else SEEDS):
            raise ValueError(f"not a high-wall {'smoke ' if smoke else ''}run name: {name!r}")
        a = arm or m[1]
        return a, int(m[m.lastindex]), S.ARMS[a]
    return parse


def patch_a1000():
    sys.path.insert(0, str(ROOT / "results/study6/train_a900"))
    import run_s6a_train as S

    _common(S)
    S.ARMS = {**S.ARMS, "A900": {**S.ARMS["A900"], "total": A1000_TOTAL}}
    S.parse = _parser(S, r"A1000h_s(\d)", "A900")
    return S


def patch_p2():
    sys.path.insert(0, str(ROOT / "results/study5/phase2_train"))
    import run_s5p2 as S
    import urdf_s6

    urdf_s6.bind_verified_urdf()  # frozen ik3.URDF names a path moved to hdd1; same sha256-pinned bind as run_s6a_train
    _common(S)
    S.parse = _parser(S, r"(S1|W|C|Dlcb05|D)h_s(\d)")

    def expected_source_rel(kind_name, seed, smoke):
        assert kind_name in ("S1", "W"), kind_name
        return Path(RUN_ROOT[smoke]) / f"{kind_name}h_s{seed}"

    S.expected_source_rel = expected_source_rel
    return S


def patch(name):
    return patch_a1000() if name.startswith("A1000h_") else patch_p2()


if __name__ == "__main__":
    argv = sys.argv[1:]
    patch(argv[argv.index("--name") + 1]).main(argv)
