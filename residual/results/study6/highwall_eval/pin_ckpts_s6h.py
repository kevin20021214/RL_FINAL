"""Study 6 high-wall evaluation: pin the checkpoints to evaluate (CPU, after the training; DESIGN_highwall_eval_20261211.md
section 3). Writes results/study6/highwall_eval/CKPT_PINS.json, which the reviewer commits; run_s6h_test.sh refuses to start
unless it is committed and identical to HEAD.

Checks, for each of the 30 runs under runs/study6/highwall_train/<name>/ (A1000h, S1h, Wh, Ch, Dh, Dlcb05h x seeds 1..5):
  status.json stopped == "complete", smoke false; check_s6h_train.json pass true, name == the run, smoke false.
Picks (fixed steps, never by the dev set): the first ckpt/step_*.pt with nominal <= step < nominal + 50,000:
  A1000h_s<k>: 600k, 900k, 1,000k;  S1h_s<k>: 300k (must be 300,032, the step the frozen FrozenStage1 reads, and the last);
  Ch / Dh / Dlcb05h_s<k>: 300k (must be the last checkpoint of the run).
and sha256 of each picked file. Cross-check: every Ch / Dh / Dlcb05h_s<k> status.json names S1h_s<k> (same folder, env_steps
300,032, model_sha256 == the S1h_s<k> pin) as its stage 1. Wh is checked (health) but nothing of it is evaluated.
An existing CKPT_PINS.json is left alone if identical, otherwise refused (delete it by hand to re-pin).

Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/highwall_eval/pin_ckpts_s6h.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

RUN_REL = "runs/study6/highwall_train"
PINS = HERE / "CKPT_PINS.json"
SEEDS = (1, 2, 3, 4, 5)
EVERY = 50000
STAGE1_STEP = 300032  # eval_s6t builds G2.FrozenStage1(s1_run, 300032, ...)
PICKS = {"A1000h": (600000, 900000, 1000000), "S1h": (300000,), "Wh": (), "Ch": (300000,), "Dh": (300000,), "Dlcb05h": (300000,)}
STAGE2 = ("Ch", "Dh", "Dlcb05h")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def steps(run: Path) -> list:
    return sorted(int(m[1]) for p in (run / "ckpt").glob("step_*.pt") if (m := re.fullmatch(r"step_(\d{8})\.pt", p.name)))


def pins(root: Path = ROOT) -> dict:
    out = {"what": "S6 high-wall evaluation checkpoint pins (DESIGN_highwall_eval_20261211.md section 3)", "runs": {}, "ckpts": {}}
    for arm, noms in PICKS.items():
        for k in SEEDS:
            name, run = f"{arm}_s{k}", root / RUN_REL / f"{arm}_s{k}"
            st = json.loads((run / "status.json").read_text())
            ck = json.loads((run / "check_s6h_train.json").read_text())
            assert st.get("stopped") == "complete" and st.get("smoke") is False, f"{name}: status not complete / smoke"
            assert ck.get("pass") is True and ck.get("name") == name and ck.get("smoke") is False, f"{name}: health check not passed"
            out["runs"][name] = {"check_s6h_train_sha256": sha256_file(run / "check_s6h_train.json")}
            have = steps(run)
            ents = []
            for nom in noms:
                s = next((s for s in have if nom <= s < nom + EVERY), None)
                assert s is not None, f"{name}: no checkpoint in [{nom}, {nom + EVERY})"
                if nom == 300000:
                    assert s == have[-1], f"{name}: 300k checkpoint {s} is not the last ({have[-1]})"
                if arm == "S1h":
                    assert s == STAGE1_STEP, f"{name}: stage 1 checkpoint {s} != {STAGE1_STEP} (frozen FrozenStage1 step)"
                rel = f"{RUN_REL}/{name}/ckpt/step_{s:08d}.pt"
                ents.append({"tag": f"p{nom // 1000}k", "nominal_step": nom, "env_steps": s, "ckpt_rel": rel,
                             "ckpt_sha256": sha256_file(root / rel)})
            if ents:
                out["ckpts"][name] = ents
    for arm in STAGE2:
        for k in SEEDS:
            s1 = json.loads((root / RUN_REL / f"{arm}_s{k}" / "status.json").read_text())["stage1"]
            (p1,) = out["ckpts"][f"S1h_s{k}"]
            assert Path(s1["run_dir"]) == root / RUN_REL / f"S1h_s{k}", f"{arm}_s{k}: stage 1 is {s1['run_dir']}"
            assert s1["env_steps"] == STAGE1_STEP and s1["model_sha256"] == p1["ckpt_sha256"], f"{arm}_s{k}: stage 1 != S1h pin"
    return out


def write(d: dict, path: Path = PINS) -> str:
    txt = json.dumps(d, indent=1, sort_keys=True) + "\n"
    if path.exists():
        assert path.read_text() == txt, f"{path} exists with other content (delete it by hand to re-pin)"
        return "unchanged"
    path.write_text(txt)
    return "written"


if __name__ == "__main__":
    d = pins()
    how = write(d)
    print(f"pin_ckpts_s6h: {len(d['runs'])} runs checked, {sum(map(len, d['ckpts'].values()))} checkpoints pinned; "
          f"{PINS.relative_to(ROOT)} {how} (sha256 {sha256_file(PINS)}); commit it before run_s6h_test.sh")
