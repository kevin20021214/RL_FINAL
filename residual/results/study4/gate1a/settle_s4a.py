"""Study 4 gate 1 stage 1A: the settle check of one candidate set (GPU, Isaac process). Runs results/ext_eval/settle_check.py's main(cand_path, out_path) unchanged (loaded by path): sim only, no policy;
30 steps holding the reset joint targets; cup displacement > 5 mm or a termination -> infeasible.
t1rl.app.launch is wrapped to set app.KIT_ROOT = --kit (a fresh Kit copy: cache/ present, no logs/). t1rl.app.close is wrapped to add
the key "s4a" (kit, code sha256 of settle_check.py and this file, candidates sha256, smoke) to the output json settle_check has just
written, before the original close (which may end the process).
--smoke: only the first 16 conditions, written to <out stem>_cands_smoke16.json next to the output (refused if present).
usage (repo root): scripts/env_sim.sh python \
    results/study4/gate1a/settle_s4a.py --cands <candidates json> --out <json> --kit <fresh Kit copy> [--smoke]
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SETTLE = ROOT / "results/ext_eval/settle_check.py"
N_SMOKE = 16


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    for k in ("cands", "out", "kit"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    out, kit, cands = ROOT / a.out, str(ROOT / a.kit), ROOT / a.cands
    assert not out.exists(), out
    if a.smoke:
        doc = json.loads(cands.read_text())
        doc.update(n=N_SMOKE, conditions=doc["conditions"][:N_SMOKE], smoke_of={"path": a.cands, "sha256": sha(cands)})
        cands = out.with_name(f"{out.stem}_cands_smoke16.json")
        cands.parent.mkdir(parents=True, exist_ok=True)
        with open(cands, "x") as f:
            json.dump(doc, f, indent=1)
    from t1rl import app

    assert os.path.realpath(app.ROOT) == str(ROOT), app.ROOT
    s4a = {"kit": kit, "smoke": a.smoke, "candidates": str(cands), "candidates_sha256": sha(cands),
           "source_candidates": {"path": a.cands, "sha256": sha(ROOT / a.cands)},
           "code_sha256": {str(f.relative_to(ROOT)): sha(f) for f in (SETTLE, Path(__file__).resolve())}}
    launch0, close0 = app.launch, app.close

    def launch(**kw):
        assert os.path.isdir(os.path.join(kit, "cache")) and not os.path.exists(os.path.join(kit, "logs")), kit
        app.KIT_ROOT = kit
        return launch0(**kw)

    def close(sim, env=None):
        d = json.loads(out.read_text())
        d["s4a"] = s4a
        out.write_text(json.dumps(d, indent=1))
        return close0(sim, env)

    app.launch, app.close = launch, close  # settle_check imports both from t1rl.app inside main()
    spec = importlib.util.spec_from_file_location("settle_check", SETTLE)
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    M.main(str(cands), str(out))


if __name__ == "__main__":
    main()
