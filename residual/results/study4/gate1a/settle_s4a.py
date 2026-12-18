"""Study 4 gate 1 stage 1A: the settle check of one candidate set (GPU, Isaac process; reports/S4_gate1a_design_20261202.md
流程 3). Runs results/ext_eval/settle_check.py's main(cand_path, out_path) unchanged (loaded by path): sim only, no policy;
30 steps holding the reset joint targets; cup displacement > 5 mm or a termination -> infeasible.
Kit root: settle_check calls t1rl.app.launch itself, which reads the module global KIT_ROOT. As every study-3 wrapper
(results/study3/m1_screen/screen_m1.launch, used through M.KIT_ROOT by m5/run_m5.py and m6/eval_final_m6.py), this process
wraps t1rl.app.launch (behaviour unchanged): it asserts the fresh Kit copy (cache/ present, no logs/), then sets
app.KIT_ROOT = --kit, app.check_stale = screen_m1.check_stale_report_only, frozen.gpu_lock = screen_m1.gpu_lock_readonly
and calls the original launch with settle_check's own arguments. t1rl.app.close is wrapped to add the key "s4a" (kit, what
was patched, code sha256 of settle_check.py and this file, candidates sha256, smoke) to the output json settle_check has
just written, before the original close (which may end the process).
--smoke: only the first 16 conditions, written to <out stem>_cands_smoke16.json next to the output (refused if present).
usage (repo root): <lerobot_so101 python> results/study3/rw_fid/run_gpu_game.py s4a_settle_<c> -- scripts/env_sim.sh python \
    results/study4/gate1a/settle_s4a.py --cands <candidates json> --out <json> --kit <fresh Kit copy> [--smoke]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SETTLE = ROOT / "results/ext_eval/settle_check.py"
N_SMOKE = 16
sys.path.insert(0, str(ROOT / "results/study3/m1_screen"))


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
    import screen_m1 as S  # numpy + stdlib at import
    from t1rl import app, frozen

    assert os.path.realpath(app.ROOT) == S.MAIN, app.ROOT
    s4a = {"kit": kit, "smoke": a.smoke, "candidates": str(cands), "candidates_sha256": sha(cands),
           "source_candidates": {"path": a.cands, "sha256": sha(ROOT / a.cands)},
           "patched": "t1rl.app.launch wrapped: KIT_ROOT = kit, check_stale = screen_m1.check_stale_report_only, "
                      "frozen.gpu_lock = screen_m1.gpu_lock_readonly (as screen_m1.launch), then the original launch; "
                      "t1rl.app.close wrapped to add this key first",
           "code_sha256": {str(f.relative_to(ROOT)): sha(f) for f in
                           (SETTLE, Path(__file__).resolve(), ROOT / "results/study3/m1_screen/screen_m1.py")}}
    launch0, close0 = app.launch, app.close

    def launch(**kw):
        assert os.path.isdir(os.path.join(kit, "cache")) and not os.path.exists(os.path.join(kit, "logs")), kit
        app.KIT_ROOT, app.check_stale, frozen.gpu_lock = kit, S.check_stale_report_only, S.gpu_lock_readonly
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
