"""Study 3 CHUNK s2 / s3: evaluation of a CHUNKLIN-R0_s<k> checkpoint (k = 1, 2, 3; the smoke evaluation and the E_wide
jobs of run_chunk_s23.sh) = results/study3/chunk/eval_chunk.py's install (imported, unchanged: runner class
dsrl_chunk.DSRLChunk, code list, status.json runner_class / wrapper) and then two changes in this process only:
  1. E.parse_name: CHUNKLIN-R0_s<k> -> ("CHUNKLIN-R0", "CHUNKLIN", "R0", k) (eval_chunk's accepts s1 only), so the
     runner is built with seed k exactly as eval_final_m6.main builds it for any run.
  2. R5.CODE gets this file; before M.shutdown status.json gets wrapper_s23 = this file (eval_chunk's own shutdown patch
     then sets runner_class and wrapper as for s1).
Decision: run_chunk_s23.py's docstring (the user, 2026-11-28, rule 1).
usage (repo root): <lerobot_so101 python> results/study3/rw_fid/run_gpu_game.py <ledger name> -- scripts/env_sim.sh \
    python results/study3/chunk_s23/eval_chunk_s23.py --run_dir <training run> --name <NAME> --out <out dir> \
    --kit <fresh Kit copy> --steps <steps> --sets <label>=<conds json> --env_seed 0
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chunk"))
sys.path.insert(0, str(HERE))
import eval_chunk as EC  # noqa: E402
import run_chunk_s23  # noqa: E402

E, M, R5 = EC.E, EC.M, EC.R5
THIS = "results/study3/chunk_s23/eval_chunk_s23.py"


def parse_name(name):
    return "CHUNKLIN-R0", "CHUNKLIN", "R0", run_chunk_s23.parse(name)


def install(argv):
    EC.install(argv)
    shutdown = M.shutdown
    out = E.ROOT / argv[argv.index("--out") + 1]

    def shutdown_s23(sim, env, client, code):
        p = out / "status.json"
        if p.exists():
            s = json.loads(p.read_text())
            s["wrapper_s23"] = THIS
            p.write_text(json.dumps(s, indent=1) + "\n")
        return shutdown(sim, env, client, code)

    E.parse_name, M.shutdown = parse_name, shutdown_s23
    R5.CODE = R5.CODE + [THIS]


if __name__ == "__main__":
    install(sys.argv[1:])
    E.main()
