"""Study 6 high-wall evaluation, GPU entry point (one Isaac process = one shard; run only via run_s6h_test.sh).
DESIGN_highwall_eval_20261211.md sections 3-5. The models trained with wall heights 4-20 cm are evaluated on the 12/10
18 cm test set through the SAME frozen functions, env seeds and modes as results/study6/fixed_wall/eval_s6f_test.py and
results/study6/joint_gate/eval_s6j.py; only the checkpoints (from the committed CKPT_PINS.json) and the output folder change:
  J  : eval_s6t.run_part6a, A1000h_s<k> @ p600k, p900k, p1000k in one shard (deterministic actor; arm "A900" = the frozen
       DSRLM6 RES_a020 path used for A900 / A), env_seed k
  D  : eval_s6t._run_stoch_models_shared_base part "6c", Dh_s<k>@300k on stage 1 S1h_s<k>@300k, modes always_on + lcb05,
       env_seed 1000 + k
  CD : same function, part "6d", Ch_s<k>@300k always_on + lcb05, then Dlcb05h_s<k>@300k always_on + lcb05, env_seed 1000 + k
  JG : eval_s6j.run (joint-model evaluation gate), A1000h_s<k>@p1000k, --block det (r 1, 2) | stoch (r 1, 2, 3), env seeds
       and eps seeds of eval_s6j.env_seed / eps_generators. eval_s6j reads its checkpoint from eval_s6f.CKPT[("A900", k)]:
       that entry is replaced in memory by the A1000h p1000k pin; out is passed explicitly. (eval_s6j writes "model":
       "A900_s<k>" into status.json and the folder is named A900_s<k>_r<r>, as analyze_s6j.block_result expects; the
       "checkpoint" field names the A1000h file and analyze_s6h asserts it equals the pin.)
Every checkpoint is re-hashed against the pin by the frozen functions before loading; the frozen modules' CODE_TO_HASH get
this folder's files appended in memory (status.json code_sha256). Nothing on disk outside the output folder is written.
Conditions: the fixed-wall test file at 180 mm (sha256 pinned, eval_s6j.load_conds), or with --smoke the first 16 items of
calib_dev_h160.json. Output runs/study6/highwall_eval/test/<shard>/ (smoke: runs/study6/highwall_eval_smoke/<shard>/).

Usage (repo root; GPU only through the driver):
  <lerobot_so101 python> results/study6/common/run_gpu_s6.py <name> -- scripts/env_sim.sh python \
      results/study6/highwall_eval/eval_s6h_test.py --group J --seed 1 --kit cache/kit_s6h_J_s1
  ... --group JG --seed 1 --block det --rep 1 --kit ...
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/joint_gate"))
import eval_s6j as SJ  # noqa: E402  (imports eval_s6f as SJ.EF and eval_s6t as SJ.T)

EF, T = SJ.EF, SJ.T
PINS_REL = "results/study6/highwall_eval/CKPT_PINS.json"
OUT_REL = {False: "runs/study6/highwall_eval/test", True: "runs/study6/highwall_eval_smoke"}
GROUPS = ("J", "D", "CD", "JG")
SEEDS = (1, 2, 3, 4, 5)
J_TAGS = ("p600k", "p900k", "p1000k")
OWN_CODE = ("results/study6/highwall_eval/DESIGN_highwall_eval_20261211.md", "results/study6/highwall_eval/eval_s6h_test.py",
            PINS_REL, "results/study6/joint_gate/eval_s6j.py", "results/study6/fixed_wall/eval_s6f_test.py")
CK_KEYS = ("tag", "nominal_step", "env_steps", "ckpt_rel", "ckpt_sha256")


def load_pins(path: Path = ROOT / PINS_REL) -> dict:
    """CKPT_PINS.json "ckpts", shape-checked: A1000h 3 tags, S1h / Ch / Dh / Dlcb05h one p300k each, seeds 1..5."""
    ck = json.loads(Path(path).read_text())["ckpts"]
    for k in SEEDS:
        assert [c["tag"] for c in ck[f"A1000h_s{k}"]] == list(J_TAGS), f"A1000h_s{k} pins"
        for arm in ("S1h", "Ch", "Dh", "Dlcb05h"):
            assert [c["tag"] for c in ck[f"{arm}_s{k}"]] == ["p300k"], f"{arm}_s{k} pins"
        for c in (x for a in ("A1000h", "S1h", "Ch", "Dh", "Dlcb05h") for x in ck[f"{a}_s{k}"]):
            assert set(c) == set(CK_KEYS) and len(c["ckpt_sha256"]) == 64 and c["ckpt_rel"].startswith("runs/study6/highwall_train/")
    return ck


def _one(pins: dict, name: str) -> dict:
    (c,) = pins[name]
    return {x: c[x] for x in CK_KEYS}


def shard_name(group: str, k: int, block: str | None = None, rep: int | None = None) -> str:
    return {"J": f"A1000h_s{k}", "D": f"Dh_s{k}", "CD": f"CDh_s{k}", "JG": f"JG/{block}/A900_s{k}_r{rep}"}[group]


def job(group: str, k: int, pins: dict) -> dict:
    """The shard job in the format of eval_s6f_test.job (J: run_part6a job; D / CD: stage 1 + model specs with modes)."""
    if group == "J":
        return {"job_id": f"A1000h_s{k}", "arm": "A900", "seed": k, "env_seed": k, "stage1": None,
                "checkpoints": [{**{x: c[x] for x in CK_KEYS}, "window": "fixwall"} for c in pins[f"A1000h_s{k}"]]}
    s1 = _one(pins, f"S1h_s{k}")
    stage1 = {"ref_id": f"S1h_s{k}", "ckpt_rel": s1["ckpt_rel"], "ckpt_sha256": s1["ckpt_sha256"]}
    if group == "D":
        models, part = [{"arm": "D", "checkpoint": _one(pins, f"Dh_s{k}"), "modes": T.PART6C_MODES[:2]}], "6c"
    elif group == "CD":
        models = [{"arm": "C", "checkpoint": _one(pins, f"Ch_s{k}"), "modes": T.PART6D_C_MODES[:2]},
                  {"arm": "Dlcb05", "checkpoint": _one(pins, f"Dlcb05h_s{k}"), "modes": T.PART6D_DLCB_MODES}]
        part = "6d"
    else:
        raise ValueError(f"no job for group {group!r}")
    return {"job_id": shard_name(group, k), "part": part, "seed": k, "env_seed": 1000 + k, "stage1": stage1,
            "models": [{**m, "modes": [list(x) for x in m["modes"]]} for m in models]}


def redirect_jg(k: int, pins: dict) -> dict:
    """In memory: eval_s6j's checkpoint table entry ("A900", k) -> the A1000h_s<k> p1000k pin."""
    (c,) = [c for c in pins[f"A1000h_s{k}"] if c["tag"] == "p1000k"]
    EF.CKPT[("A900", k)] = (c["tag"], c["nominal_step"], c["env_steps"], c["ckpt_rel"], c["ckpt_sha256"])
    assert SJ.ckpt(k) == {x: c[x] for x in CK_KEYS}
    return c


def run(group: str, k: int, block, rep, smoke: bool, kit: str, pins: dict | None = None):
    pins = pins or load_pins()
    conds, cpath, csha = SJ.load_conds(smoke)
    out = ROOT / OUT_REL[smoke] / shard_name(group, k, block, rep)
    if OWN_CODE[0] not in T.CODE_TO_HASH:  # eval_s6j hashes T.CODE_TO_HASH + its OWN_CODE, so one append covers all paths
        T.CODE_TO_HASH = T.CODE_TO_HASH + OWN_CODE
    if group == "JG":
        c = redirect_jg(k, pins)
        print(f"[eval_s6h_test] JG A1000h_s{k} p1000k {c['ckpt_rel']} sha256={c['ckpt_sha256']} block={block} rep={rep} "
              f"env_seed={SJ.env_seed(block, k, rep)} conds={cpath} sha256={csha} n={len(conds)} out={out}", flush=True)
        return SJ.run(k, block, rep, conds, cpath, csha, out, kit, smoke)
    j = job(group, k, pins)
    jsha = hashlib.sha256(json.dumps(j, sort_keys=True).encode()).hexdigest()
    print(f"[eval_s6h_test] group={group} job={json.dumps(j)} job_sha256={jsha} conds={cpath} sha256={csha} n={len(conds)} "
          f"out={out}", flush=True)
    if group == "J":
        return T.run_part6a(j, conds, cpath, csha, out, kit, jsha, smoke)
    return T._run_stoch_models_shared_base(j["part"], j["job_id"], k, j["env_seed"], j["stage1"], j["models"], conds, cpath,
                                           csha, out, kit, jsha, smoke)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Study 6 high-wall evaluation: one shard.")
    ap.add_argument("--group", choices=GROUPS, required=True)
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    ap.add_argument("--block", choices=tuple(SJ.BLOCKS))
    ap.add_argument("--rep", type=int, choices=(1, 2, 3))
    ap.add_argument("--smoke", action="store_true", help="first 16 items of calib_dev_h160.json (never the test file)")
    ap.add_argument("--kit", required=True, help="fresh Kit copy relative to repo root")
    a = ap.parse_args(argv)
    if (a.group == "JG") != (a.block is not None and a.rep is not None):
        ap.error("--block and --rep go with --group JG only (and both are needed there)")
    if a.group == "JG":
        SJ.env_seed(a.block, a.seed, a.rep)  # refuses det r3
    run(a.group, a.seed, a.block, a.rep, a.smoke, a.kit)


if __name__ == "__main__":
    main()
