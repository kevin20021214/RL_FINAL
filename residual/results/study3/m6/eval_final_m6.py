"""Study 3 M6 final evaluation of one trained RL run (Isaac process, env_isaaclab). Inference only.
Rules reviews/S3_M6_rules_20261123.md section 2; request reviews/S3_M6_request_20261123.md section 4.1 / 4.3.

= run_m5.py's start-up (screen_m1.launch with a fresh Kit copy, the frozen make_env(16, env seed), VLA server on the
weak SFT 010000) -> dsrl_m6.DSRLM6 (= dsrl_x.DSRLX; for evaluation only the actor matters) -> per nominal step the
checkpoint ckpt/step_<s>.pt of the training run with the smallest actual step >= nominal (none: stop); its actor
weights only (shapes asserted against the variant; the file's sha256 must be a committed manifest's model) -> the
frozen evaluate (deterministic actor) on every set.
Where the frozen evaluate writes: it names its files after runner.c["env_steps"] and writes under runner.run_dir
(eval/eval_<steps>.json, eval/actions_<steps>.npz, logs/eval.jsonl). So per checkpoint env_steps = the checkpoint's
actual step, and per set run_dir = <out>/<label>. Asserted before each evaluation: env_steps == that step and neither
file exists yet (nothing is overwritten); after it: both exist and the json's episodes are the set's ids in order.
The training run folder is only read; the runner's own run_dir is <out> (its empty ckpt/ and eval/ stay there).
Actor guard: on a fixed random input the loaded actor's deterministic output must differ from the zero-initialised
actor's (all zeros; step-0 checkpoints exempt) and equal that of a second copy loaded independently from the file.
Writes <out>/status.json, <out>/per_placement.csv (COLS), <out>/<label>/{eval,logs}/..., <out>/logs/vla_server.log.
usage (repo root): <lerobot_so101 python> results/study3/m1_screen/run_gpu.py s3m6_final_<NAME> -- scripts/env_sim.sh \
    python results/study3/m6/eval_final_m6.py --run_dir <training run> --name OURS-R0_s1 --out <out dir> \
    --kit <fresh Kit copy> --steps 500000,550000,600000 --sets final=<conds json>,ewide=<conds json> [--env_seed 0]
"""
import argparse
import copy
import csv
import hashlib
import json
import re
import sys
import time
import traceback
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "results/study3/m5"))
import run_m5 as R5  # noqa: E402  (CKPT, ARTIFACT, sha; R5.M = screen_m1: launch, shutdown)

M = R5.M
VARIANT = {"OURS": "OURS", "RES": "RES_a020", "WIDE2": "WIDE"}
COLS = ["name", "arm_group", "seed", "ckpt_step", "set", "cond", "group", "max_stage", "grasp", "lift", "success",
        "outcome", "length"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse_name(name):
    """OURS-R0_s1 -> ("OURS-R0", "OURS", "R0", 1); WIDE2_s0 -> ("WIDE2", "WIDE", "R0", 0)."""
    m = re.fullmatch(r"(OURS|RES)-(R0|R2)_s(\d+)|WIDE2_s(\d+)", name)
    assert m, f"unknown run name {name}"
    if m[4] is not None:
        return "WIDE2", VARIANT["WIDE2"], "R0", int(m[4])
    return f"{m[1]}-{m[2]}", VARIANT[m[1]], m[2], int(m[3])


def pick_ckpts(run_dir, steps):
    """-> [(nominal, actual step, path)]: the smallest actual step >= nominal; none -> ValueError."""
    have = sorted(int(p.stem[len("step_"):]) for p in Path(run_dir, "ckpt").glob("step_*.pt"))
    out = []
    for s in steps:
        got = [a for a in have if a >= s]
        if not got:
            raise ValueError(f"no checkpoint at or after step {s} in {run_dir}/ckpt (have {have})")
        out.append((s, got[0], Path(run_dir, "ckpt", f"step_{got[0]:08d}.pt")))
    assert len({a for _, a, _ in out}) == len(out), f"two nominal steps share a checkpoint: {out}"
    return out


def load_sets(spec):
    """'final=a.json,ewide=b.json' -> [(label, path, conds)]; ids unique."""
    sets = []
    for item in spec.split(","):
        label, path = item.split("=", 1)
        assert re.fullmatch(r"[A-Za-z0-9_]+", label) and label not in [s[0] for s in sets], label
        conds = json.loads(Path(ROOT, path).read_text())["conditions"]
        ids = [c["id"] for c in conds]
        assert conds and len(set(ids)) == len(ids), path
        sets.append((label, path, conds))
    return sets


def actor_out(actor):
    """Deterministic actor output on a fixed random input (16 states)."""
    from t1rl.rl import dsrl as D

    g = torch.Generator().manual_seed(60)
    dev = next(actor.parameters()).device
    feat, low = torch.randn(16, D.FEAT_DIM, generator=g), torch.randn(16, D.LOW_DIM, generator=g)
    with torch.no_grad():
        return actor(feat.to(dev), low.to(dev), deterministic=True)[0]


def load_actor(runner, pristine, path, step):
    """Load only the actor of checkpoint `path` (actual step `step`) into runner; guards (module docstring)."""
    h = sha(path)
    commits = [json.loads(p.read_text()) for p in Path(path).parent.glob("commits/*.json")]
    assert any(c["env_steps"] == step and c["model"]["sha256"] == h for c in commits), f"{path}: no committed manifest"
    st = torch.load(path, map_location=runner.dev, weights_only=False)
    assert st["counters"]["env_steps"] == step, (path, st["counters"]["env_steps"])
    want = runner.sac.actor.state_dict()
    assert set(st["actor"]) == set(want) and all(st["actor"][k].shape == want[k].shape for k in want), \
        f"{path}: actor shapes do not match variant {runner.variant}"
    runner.sac.actor.load_state_dict(st["actor"])
    twin = copy.deepcopy(pristine)
    twin.load_state_dict(torch.load(path, map_location=runner.dev, weights_only=False)["actor"])
    a, z = actor_out(runner.sac.actor), actor_out(pristine)
    assert not z.any(), "the zero-initialised actor is not zero"
    assert torch.equal(a, actor_out(twin)), f"{path}: two loads of the actor differ"
    assert step == 0 or a.any(), f"{path}: the loaded actor equals the zero-initialised one"
    runner.c["env_steps"] = step
    return h


def evaluate_all(runner, out, picks, sets, who):
    """Every checkpoint on every set through the frozen evaluate. who = (name, arm_group, seed). -> (csv rows, evals)."""
    rows, evals = [], []
    pristine = copy.deepcopy(runner.sac.actor)
    for nominal, step, path in picks:
        h = load_actor(runner, pristine, path, step)
        for label, _, conds in sets:
            d = Path(out, label)
            for sub in ("eval", "logs"):
                (d / sub).mkdir(parents=True, exist_ok=True)
            files = [d / "eval" / f"eval_{step:08d}.json", d / "eval" / f"actions_{step:08d}.npz"]
            assert not any(f.exists() for f in files), f"would overwrite {files}"
            runner.run_dir = str(d)
            assert runner.c["env_steps"] == step
            summ = runner.evaluate(conds, f"{label}_{nominal}")
            assert all(f.exists() for f in files), files
            ev = json.loads(files[0].read_text())
            assert [e["cond"] for e in ev["episodes"]] == [c["id"] for c in conds]
            grp = {c["id"]: c.get("group", "") for c in conds}
            for e in ev["episodes"]:
                ms = max(s for _, s in e["stages"])
                rows.append([*who, step, label, e["cond"], grp[e["cond"]], ms, int(ms >= 1), int(ms >= 2),
                             int(e["outcome"] == "strict"), e["outcome"], e["length"]])
            evals.append({"nominal": nominal, "ckpt_step": step, "ckpt_sha256": h, "set": label, "n": summ["n"],
                          "termination_mismatch": summ["termination_mismatch"], "wall_s": round(summ["wall_s"], 1)})
    return rows, evals


def write_csv(path, rows):
    with open(path, "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    for k in ("run_dir", "name", "out", "kit", "steps", "sets"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--env_seed", type=int, default=0)
    args = p.parse_args()
    run, out = ROOT / args.run_dir, ROOT / args.out
    assert run.is_dir() and not out.resolve().is_relative_to(run.resolve()), (run, out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "logs").mkdir()
    status = {"name": args.name, "args": vars(args), "start": time.time(), "stopped": None}
    put = lambda: (out / "status.json").write_text(json.dumps(status, indent=1) + "\n")  # noqa: E731
    put()
    M.KIT_ROOT = str(ROOT / args.kit)
    sim = env = client = None
    code = 1
    try:
        arm_group, variant, arm, seed = parse_name(args.name)
        picks = pick_ckpts(run, [int(s) for s in args.steps.split(",")])
        sets = load_sets(args.sets)
        art = json.loads(Path(ROOT, R5.ARTIFACT).read_text())
        assert art["checkpoint_root"] == R5.CKPT and R5.sha(f"{R5.CKPT}/model.safetensors") == art["files"]["model.safetensors"]
        code_files = ["results/study3/m6/eval_final_m6.py", "results/study3/m6/dsrl_m6.py",
                      *[f for f in R5.CODE if not f.endswith("dev_conds.json")]]
        status.update(arm_group=arm_group, variant=variant, arm=arm, seed=seed, env_seed=args.env_seed,
                      training_run=str(run), training_config_sha256=sha(run / "config.yaml"),
                      checkpoints=[{"nominal": s, "step": a, "path": str(q), "sha256": sha(q)} for s, a, q in picks],
                      sets={lab: {"path": pa, "sha256": sha(ROOT / pa), "n": len(c)} for lab, pa, c in sets},
                      sft_model_sha256=art["files"]["model.safetensors"], runner_class="dsrl_m6.DSRLM6",
                      code_sha256={f: R5.sha(f) for f in code_files})
        put()
        sim = M.launch()
        import dsrl_m6  # imports t1rl.rl.dsrl, which needs the running app
        from t1rl.rl import dsrl as D
        from t1rl.rl.vla_client import VLAClient

        env = D.make_env(16, args.env_seed)
        client = VLAClient(str(ROOT / R5.CKPT), str(out / "logs/vla_server.log"))
        runner = dsrl_m6.DSRLM6(env, client, arm, seed, str(out), device=env.device, variant=variant)
        obs, _ = env.reset()
        runner._reset_all(obs)  # the frozen evaluate needs self.ep
        status["ready_s"] = round(time.time() - status["start"], 1)
        put()
        rows, status["evaluations"] = evaluate_all(runner, out, picks, sets, (args.name, arm_group, seed))
        write_csv(out / "per_placement.csv", rows)
        status.update(stopped="complete", termination_mismatch=sum(e["termination_mismatch"] for e in status["evaluations"]))
        code = 0
    except BaseException:
        status["error"] = traceback.format_exc()
        status["stopped"] = "error"
        traceback.print_exc()
    finally:
        status["end"] = time.time()
        put()
        sys.stdout.flush()
        M.shutdown(sim, env, client, code)


if __name__ == "__main__":
    main()
