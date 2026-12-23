"""Study 6 gate redesign, analysis (CPU).

Reads the 5 shards runs/study6/gate_redesign/test/A900_s<k>/ (status complete, mismatch 0, pinned conds, eval json and dec_log
sha256 == status.json, episode ids == the test file's) and the references runs/study6/joint_gate/det/A900_s<k>_r{1,2}/
{always_on,lcb05} (per model: mean rate of the two repeats). Writes runs/study6/gate_redesign/analysis_s6g.json.
Per mode: strict success per model and pooled; paired differences vs both
references (mean, 95% t(4) interval, same-sign models, verdict rule of analyze_s6j); gate open share overall and by stage;
first 2 decisions after the grasp both open; flip rate; outcomes and the furthest stage of failures. Descriptive, uncorrected.
--smoke: checks the smoke shard's structure (no references) and prints open shares.

Usage (repo root):
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY \
      results/study6/gate_redesign/analyze_s6g.py [--smoke]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "results/study6/common"))
import s6_guard  # noqa: E402

s6_guard.install()

import json  # noqa: E402

sys.path.insert(0, str(ROOT / "results/study6/joint_gate"))
import analyze_s6j as AJ  # noqa: E402

sys.path.insert(0, str(HERE))
import eval_s6g as G  # noqa: E402

J, AN = G.J, AJ.AN
OUT_ROOT = ROOT / "runs/study6/gate_redesign"
SHARDS = ROOT / G.OUT_REL
SMOKE_SHARD = ROOT / G.SMOKE_REL / "A900_s1"
REF_ROOT = ROOT / J.OUT_REL / "det"
REFS = ("always_on", "lcb05")


def running(dec_log: list, eps: list, n_env: int = 16) -> list:
    """Per episode: [(stage, on)] of the decisions taken while it ran (16 m < length), in decision order."""
    by_b = {}
    for dl in dec_log:
        by_b.setdefault(dl["batch"], []).append(dl)
    out = []
    for j, ep in enumerate(eps):
        bi, jj = divmod(j, n_env)
        out.append([(int(dl["stage"][jj]), bool(dl["on"][jj])) for dl in sorted(by_b.get(bi, []), key=lambda d: d["m"])
                    if 16 * dl["m"] < int(ep["length"])])
    return out


def grasp_flip(seqs: list) -> dict:
    """Grasped episodes (first decision with stage >= 1 and >= 2 running decisions from there): count and how many had both of
    the first 2 decisions from the grasp open; flips = consecutive running decision pairs (all episodes) where on changes."""
    g = [0, 0]
    fl = [0, 0]
    for s in seqs:
        i = next((t for t, (st, _) in enumerate(s) if st >= 1), None)
        if i is not None and len(s) - i >= 2:
            g[1] += 1
            g[0] += int(s[i][1] and s[i + 1][1])
        fl[0] += sum(a[1] != b[1] for a, b in zip(s, s[1:]))
        fl[1] += max(len(s) - 1, 0)
    return {"first2_open": g, "flips": fl}


def gate_stats(pairs: list) -> dict:
    """pairs = [(eps, dec_log)] -> open share pooled + by stage, grasp / flip counts."""
    by_stage = [[0, 0] for _ in AJ.STAGE_LABEL]
    seqs = []
    for eps, dl in pairs:
        for s, (a, b) in enumerate(AJ.stage_gate(dl, eps)):
            by_stage[s][0] += a
            by_stage[s][1] += b
        seqs += running(dl, eps)
    return {"pooled": [sum(a for a, _ in by_stage), sum(b for _, b in by_stage)], "by_stage": by_stage, **grasp_flip(seqs)}


def analyze(shards: Path = SHARDS, ref_root: Path = REF_ROOT) -> dict:
    conds, cpath, csha = J.load_conds(False)
    ids = [int(c["id"]) for c in conds]
    data = {}
    for k in J.MODELS:
        sdir = shards / f"A900_s{k}"
        st = json.loads((sdir / "status.json").read_text())
        assert (st["model"], st["env_seed"], [e["mode_dir"] for e in st["modes"]]) == (f"A900_s{k}", k, list(G.MODES)), sdir
        for mode in G.MODES:
            data[mode, k] = [AJ.read_mode(sdir, mode, csha, ids)]
        for r in (1, 2):
            rdir = ref_root / f"A900_s{k}_r{r}"
            st = json.loads((rdir / "status.json").read_text())
            assert (st["model"], st["block"], st["rep"], st["env_seed"]) == (f"A900_s{k}", "det", r, J.env_seed("det", k, r)), rdir
            for mode in REFS:
                data.setdefault((mode, k), []).append(AJ.read_mode(rdir, mode, csha, ids))
    res = {}
    for mode in REFS + G.MODES:
        counts = [[sum(x["outcome"] == "strict" for x in eps) for eps, _ in data[mode, k]] for k in J.MODELS]
        rate = [sum(c) / (240 * len(c)) for c in counts]
        allep = [x for k in J.MODELS for eps, _ in data[mode, k] for x in eps]
        res[mode] = {"counts": counts, "model_rate": rate, "pooled": [sum(map(sum, counts)), len(allep)], **AN.failures(allep)}
        if mode != "always_on":
            res[mode]["gate"] = gate_stats([p for k in J.MODELS for p in data[mode, k]])
    for mode in G.MODES:
        for ref in REFS:
            p = AN.paired(res[mode]["model_rate"], res[ref]["model_rate"])
            v, same = AJ.verdict(p)
            res[mode][f"vs_{ref}"] = {**p, "verdict": v, "same_sign_models": same}
    return {"what": "S6 gate redesign analysis; descriptive, uncorrected",
            "conds": {"path": cpath, "sha256": csha, "n": len(conds)}, "modes": res}


def smoke(sdir: Path = SMOKE_SHARD) -> int:
    """Structure of the smoke shard (no references): complete, smoke, 5 modes in order, mismatch 0, sha256s, ids; open shares."""
    conds, _, csha = J.load_conds(True)
    ids = [int(c["id"]) for c in conds]
    st = json.loads((sdir / "status.json").read_text())
    assert st["stopped"] == "complete" and st["termination_mismatch"] == 0 and st["smoke"] is True, sdir
    assert st["conds"]["sha256"] == csha and st["enable_enhanced_determinism"] is False, sdir
    assert [e["mode_dir"] for e in st["modes"]] == list(G.MODES), sdir
    parts = []
    for e in st["modes"]:
        assert e["termination_mismatch"] == 0 and len(e["files"]) == 5, e["mode_dir"]
        for rel, h in e["files"].items():
            assert AN.sha256_file(sdir / rel) == h, f"{sdir / rel}: sha256 changed"
        mode = e["mode_dir"]
        eps = json.loads((sdir / mode / "eval/eval_00900096.json").read_text())["episodes"]
        dl = json.loads((sdir / mode / "dec_log.json").read_text())
        assert [int(x["cond"]) for x in eps] == ids, f"{mode}: episode ids"
        assert all({"a_mean", "a_std", "lcb05", "on", "stage"} <= d.keys() and d["mode"] == mode for d in dl), mode
        on_k, dec_n = J.gate_counts(dl, eps)
        assert (on_k, dec_n) == (e["on_k"], e["dec_n"]) and (mode != "off" or on_k == 0), mode
        ok = sum(x["outcome"] == "strict" for x in eps)
        parts.append(f"{mode} {ok}/{len(eps)} strict, open {on_k}/{dec_n}")
    print("analyze_s6g --smoke: structure ok; " + "; ".join(parts))
    return 0


def main(argv=None, shards: Path = SHARDS, ref_root: Path = REF_ROOT, out_root: Path = OUT_ROOT, smoke_dir: Path = SMOKE_SHARD):
    argv = sys.argv[1:] if argv is None else argv
    assert argv in ([], ["--smoke"]), "usage: analyze_s6g.py [--smoke]"
    if argv:
        return smoke(smoke_dir)
    a = analyze(shards, ref_root)
    (out_root / "analysis_s6g.json").write_text(json.dumps(a, indent=1) + "\n")
    print("analyze_s6g: " + "; ".join(f"{mode} {100 * a['modes'][mode]['pooled'][0] / a['modes'][mode]['pooled'][1]:.1f}% "
                                      f"vs on {100 * a['modes'][mode]['vs_always_on']['mean']:+.1f} pp "
                                      f"vs gate {100 * a['modes'][mode]['vs_lcb05']['mean']:+.1f} pp" for mode in G.MODES)
          + f" -> {out_root / 'analysis_s6g.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
