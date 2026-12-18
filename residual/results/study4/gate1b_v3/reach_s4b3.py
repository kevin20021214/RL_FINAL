"""Study 4 gate 1 stage 1B-v3: the reachability pre-check of one F5-BRIDGE candidates file (CPU, numpy). The user, session
4acc6f3a transcript line 15819 (reviews/S4_gate1b_v3_request_20261203.md 二.1); design reports/S4_gate1b_v3_design_20261203.md
section 3. Runs results/study4/gate1a/reach_s4a.py's reach() (imported, unchanged: same_pose and workspace residuals,
reachable iff < 5 mm) and writes <stem>_reach.json next to the candidates file (f5b_calib_candidates.json ->
f5b_calib_reach.json), adding "summary_cells" (per cell of the candidates file: n, same_pose_ok, workspace_ok) and
"s4b3_code_sha256" (this file). Never overwritten. Pattern: results/study4/gate1b_v2/reach_s4b2.py.
usage (repo root): CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 <lerobot_so101 python> results/study4/gate1b_v3/reach_s4b3.py \
    <candidates json> [...]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gate1a"))
import reach_s4a as RS  # noqa: E402  (imported, unchanged)


def out_path(cand):
    cand = Path(cand)
    return cand.with_name(cand.name.replace("_candidates.json", "_reach.json"))


def run(cand, tcp=None, K=None):
    out = out_path(cand)
    assert out != Path(cand) and not out.exists(), f"{out}: not overwritten"
    r = RS.reach(cand, tcp, K)
    cell = {c["id"]: c["cell"] for c in json.loads(Path(cand).read_text())["conditions"]}
    r["summary_cells"] = {str(i): {k: sum(cell[x["id"]] == i and (k == "n" or x[k]) for x in r["conditions"])
                                   for k in ("n", "same_pose_ok", "workspace_ok")} for i in sorted(set(cell.values()))}
    r["s4b3_code_sha256"] = {"results/study4/gate1b_v3/reach_s4b3.py": RS.sha(__file__)}
    with open(out, "x") as f:
        json.dump(r, f, indent=1)
    return out, r


if __name__ == "__main__":
    assert sys.argv[1:], "usage: reach_s4b3.py <candidates json> [...]"
    tcp, K = RS.ik3.TCP(), RS.reach2.load()
    for c in sys.argv[1:]:
        out, r = run(c, tcp, K)
        print(out, json.dumps(r["summary"]), "tray", round(r["tray"]["same_pose_m"], 4), round(r["tray"]["workspace_m"], 4))
        print("cells", json.dumps(r["summary_cells"]))
