"""Study 3 CHUNK: evaluation of a CHUNK checkpoint (used by run_smoke_chunk.sh) through results/study3/m6/eval_final_m6.py
(imported, its main run unchanged) = results/study3/ronly/eval_ronly.py's four changes (copied; that file is not touched)
with the CHUNK names and runner:
  1. E.parse_name: CHUNK80-R0_s1 -> ("CHUNK80-R0", "CHUNK80", "R0", 1); CHUNKLIN likewise.
  2. right after M.launch, dsrl_m6.DSRLM6 = dsrl_chunk.DSRLChunk in the loaded module (E.main passes variant = the mode).
  3. R5.CODE gets dsrl_ronly.py, dsrl_chunk.py, chunk_map.py and this file.
  4. before M.shutdown, status.json's runner_class -> "dsrl_chunk.DSRLChunk", wrapper = this file.
Decision: dsrl_chunk.py's docstring (the user, session c18c8ac2 line 18251: 「排在後面」).
usage (repo root): <lerobot_so101 python> results/study3/rw_fid/run_gpu_game.py <ledger name> -- scripts/env_sim.sh \
    python results/study3/chunk/eval_chunk.py --run_dir <training run> --name <NAME> --out <out dir> \
    --kit <fresh Kit copy> --steps <steps> --sets dev=<conds json> --env_seed 0
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m6"))
sys.path.insert(0, str(HERE))
import eval_final_m6 as E  # noqa: E402
import run_chunk  # noqa: E402

M, R5 = E.M, E.R5


def parse_name(name):
    mode = run_chunk.parse(name)
    return f"{mode}-R0", mode, "R0", 1


def install(argv):
    launch, shutdown = M.launch, M.shutdown
    out = E.ROOT / argv[argv.index("--out") + 1]

    def launch_chunk():
        sim = launch()
        sys.path.insert(0, str(HERE.parent / "ronly"))
        import dsrl_m6
        import dsrl_chunk

        dsrl_m6.DSRLM6 = dsrl_chunk.DSRLChunk
        return sim

    def shutdown_chunk(sim, env, client, code):
        p = out / "status.json"
        if p.exists():
            s = json.loads(p.read_text())
            s.update(runner_class="dsrl_chunk.DSRLChunk", wrapper="results/study3/chunk/eval_chunk.py")
            p.write_text(json.dumps(s, indent=1) + "\n")
        return shutdown(sim, env, client, code)

    E.parse_name, M.launch, M.shutdown = parse_name, launch_chunk, shutdown_chunk
    R5.CODE = R5.CODE + ["results/study3/ronly/dsrl_ronly.py", "results/study3/chunk/dsrl_chunk.py",
                         "results/study3/chunk/chunk_map.py", "results/study3/chunk/eval_chunk.py"]


if __name__ == "__main__":
    install(sys.argv[1:])
    E.main()
