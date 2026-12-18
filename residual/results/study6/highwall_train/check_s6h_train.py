"""Study 6 high-wall training: health check after each run (CPU, read-only on the run folder; writes
<run_dir>/check_s6h_train.json). The frozen checks, unchanged on disk, run with run_s6h_train's patch (same F5B dict, so
check_s4b3.resets tests every reset against wall height 0.04-0.20):
  A1000h_* -> results/study6/train_a900/check_s6a_train.check   (eval points 0..1,000,000; windows p500k-p600k and
              p800k-p900k) + item ckpt_1000k (a checkpoint in [1,000,000, 1,050,000), not in smoke)
  others   -> results/study5/phase2_train/check_s5p2.check
plus two items: highwall_config (config.yaml highwall_train true, recorded wall height [0.04, 0.2]) and
wall_height_above_0p14 (the largest reset wall height in logs/episodes.jsonl > 0.14: the new range was really used).
Exit: the frozen check's code (0 pass, 3 crashed_or_interrupted, 4 nonfinite_or_mismatch); 5 if only the added items fail.
--walls <run_dir>...: smoke check, pooled over the runs: every reset wall height within [0.04, 0.20] (+-5e-5) and max > 0.14;
prints one JSON line, exit 0 / 1.
usage (repo root): PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= <lerobot_so101 python> \
    results/study6/highwall_train/check_s6h_train.py <run_dir> | --walls <run_dir>...
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import json  # noqa: E402

sys.path.insert(0, str(HERE))
import run_s6h_train as W  # noqa: E402

TOL = 5e-5  # = check_s4b3.TOL


def wall_heights(run):
    """reset wall heights of logs/episodes.jsonl, derived as check_s4b3.resets does (wall z - 0.74 + 0.10)."""
    p = Path(run) / "logs/episodes.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    return [r["initial_condition"]["wall_pos"][2] - 0.74 + 0.10 for r in rows if isinstance(r.get("initial_condition"), dict)]


def walls(runs):
    h = [v for r in runs for v in wall_heights(r)]
    lo, hi = W.WALL_NEW
    ok = bool(h) and all(lo - TOL <= v <= hi + TOL for v in h) and max(h) > W.WALL_OLD[1]
    return {"runs": [str(r) for r in runs], "n": len(h), "min": min(h, default=None), "max": max(h, default=None),
            "above_0p14": sum(v > W.WALL_OLD[1] for v in h), "ok": ok}


def check(run):
    import yaml

    run = Path(run)
    st = json.loads((run / "status.json").read_text())
    a1000 = st["name"].startswith("A1000h_")
    if a1000:
        W.patch_a1000()
        import check_s6a_train as CK
    else:
        W.patch_p2()
        import check_s5p2 as CK
    r = CK.check(run)
    cfg = yaml.safe_load((run / "config.yaml").read_text()) if (run / "config.yaml").exists() else {}
    h = wall_heights(run)
    r["items"]["highwall_config"] = (cfg.get("highwall_train") is True
                                     and ((cfg.get("training_conditions") or {}).get("f5b") or {}).get("wall_height") == list(W.WALL_NEW))
    r["items"]["wall_height_above_0p14"] = max(h, default=0.0) > W.WALL_OLD[1]
    if a1000 and not r["smoke"]:
        s = CK.CR.pick(r["checkpoints"], W.A1000_TOTAL)
        r["items"]["ckpt_1000k"] = s is not None and s < W.A1000_TOTAL + CK.EVERY
        r["ckpt_1000k"] = s
    r["wall_height"] = {"n": len(h), "min": min(h, default=None), "max": max(h, default=None)}
    r["exit"] = CK.CR.EXIT[r["kind"]] or (0 if all(r["items"].values()) else 5)
    r["pass"] = r["exit"] == 0
    return r


if __name__ == "__main__":
    if sys.argv[1] == "--walls":
        w = walls(sys.argv[2:])
        print(json.dumps(w))
        sys.exit(0 if w["ok"] else 1)
    r = check(sys.argv[1])
    Path(sys.argv[1], "check_s6h_train.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))
    sys.exit(r["exit"])
