"""Study 3 RONLY: evaluation of a RONLY checkpoint through results/study3/m6/eval_final_m6.py (imported, its main run
unchanged). eval_final_m6 cannot take a RONLY run as it is: parse_name refuses the name and it builds dsrl_m6.DSRLM6
with the RES_a020 variant (a 37-dim actor; load_actor's shape check refuses the 5-dim checkpoint). This wrapper changes
exactly four things, in this process only:
  1. E.parse_name: RONLY-R0_s<k> -> ("RONLY-R0", "RES_a020", "R0", k) (arm_group in per_placement.csv = RONLY-R0).
  2. the runner class: right after M.launch (dsrl_m6 needs the running app) dsrl_m6.DSRLM6 is set to
     dsrl_ronly.DSRLRonly in the loaded module, so E.main's `dsrl_m6.DSRLM6(env, client, arm, seed, out, device=...,
     variant=...)` builds the RONLY runner (w = exact zeros, 5-dim actor).
  3. R5.CODE gets dsrl_ronly.py and this file, so status.json's code_sha256 lists them.
  4. before M.shutdown: status.json's runner_class "dsrl_m6.DSRLM6" (a literal in E.main) is rewritten to
     "dsrl_ronly.DSRLRonly" and wrapper = this file is added.
Everything else is E.main's: checkpoint pick, actor-only load and guards, sets, env seed, deterministic actor, outputs
<out>/<label>/eval/eval_<step>.json, actions_<step>.npz, <out>/per_placement.csv (same columns), status.json.
usage (repo root): <lerobot_so101 python> results/study3/m6/run_gpu_rd.py s3m6_ewide_<NAME> -- scripts/env_sim.sh \
    python results/study3/ronly/eval_ronly.py --run_dir <training run> --name RONLY-R0_s1 --out <out dir> \
    --kit <fresh Kit copy> --steps 500000,550000,600000 --sets ewide=<conds json> --env_seed 0
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m6"))
import eval_final_m6 as E  # noqa: E402

M, R5 = E.M, E.R5


def parse_name(name):
    m = re.fullmatch(r"RONLY-R0_s(\d+)", name)
    assert m, f"unknown run name {name}"
    return "RONLY-R0", "RES_a020", "R0", int(m[1])


def install(argv):
    """The four changes of the module docstring; argv = the program's arguments (for --out)."""
    launch, shutdown = M.launch, M.shutdown
    out = E.ROOT / argv[argv.index("--out") + 1]

    def launch_ronly():
        sim = launch()
        sys.path.insert(0, str(HERE))
        import dsrl_m6
        import dsrl_ronly

        dsrl_m6.DSRLM6 = dsrl_ronly.DSRLRonly
        return sim

    def shutdown_ronly(sim, env, client, code):
        p = out / "status.json"
        if p.exists():
            s = json.loads(p.read_text())
            s.update(runner_class="dsrl_ronly.DSRLRonly", wrapper="results/study3/ronly/eval_ronly.py")
            p.write_text(json.dumps(s, indent=1) + "\n")
        return shutdown(sim, env, client, code)

    E.parse_name, M.launch, M.shutdown = parse_name, launch_ronly, shutdown_ronly
    R5.CODE = R5.CODE + ["results/study3/ronly/dsrl_ronly.py", "results/study3/ronly/eval_ronly.py"]


if __name__ == "__main__":
    install(sys.argv[1:])
    E.main()
