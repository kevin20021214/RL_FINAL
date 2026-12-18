"""Study 6 far-cup training on 10 cm walls, amendment 1 (AMENDMENT_1_order_20261218.md): eval_s6rq.py with a pins file that
may hold only the models trained so far. Run only via run_s6rq_eval_one.sh.
Why a wrapper: the frozen eval_s6rq.load_pins asserts that CKPT_PINS_s6rq.json holds all 15 models, so with the new order
(train one model, pin it, evaluate it, then train the next) the frozen entry point refuses every shard until the 15th model.
In memory only (nothing on disk is edited):
  - eval_s6rq.load_pins -> load_pins below: a full file goes to the frozen function unchanged; a partial file gets the same
    per-entry checks (one p1000k pin, the frozen key set, a 64-hex sha256, ckpt_rel under the model's own run folder) for
    the entries it holds, and must not name any other model. A model that is not pinned fails in eval_s6rq.pin (KeyError).
  - eval_s6rq.OWN_CODE += the amendment, this file and pin_one_s6rq.py, so status.json code_sha256 records them too (the
    analysis does not compare code hashes).
Everything else is eval_s6rq.main / eval_s6rq.run unchanged (items, modes, classes, env seeds, output folders).
Usage (repo root):
  shard (GPU, only via the driver): <launcher> <name> -- scripts/env_sim.sh python results/study6/rlood_cup_h10/eval_s6rq_one.py \
      --group Aq --seed 1 --rep 1 --kit cache/kit_...            (the eval_s6rq.py arguments)
  CPU: eval_s6rq_one.py --check-pins PINS NAME [NAME ...]        (exit 0 if every NAME is pinned and the file passes load_pins)
  CPU: eval_s6rq_one.py --analyze-smoke                          (analyze_s6rq.py --smoke with load_pins above)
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
import eval_s6rq as Q  # noqa: E402

E = Q.E
FROZEN_LOAD_PINS = Q.load_pins
AMEND_CODE = (f"{Q.D_REL}/AMENDMENT_1_order_20261218.md", f"{Q.D_REL}/eval_s6rq_one.py", f"{Q.D_REL}/pin_one_s6rq.py")


def load_pins(path: Path | None = None) -> dict:
    ck =json.loads(Path(path or ROOT / Q.PINS_REL).read_text())["ckpts"]
    want = {E.name(g, k) for g in Q.NEW_GROUPS for k in Q.SEEDS}
    if set(ck) == want:
        return FROZEN_LOAD_PINS(path)
    assert ck and set(ck) < want, sorted(ck)
    for n in ck:
        (c,) = ck[n]
        assert set(c) == set(E.CK_KEYS) and c["tag"] == "p1000k" and len(c["ckpt_sha256"]) == 64, f"{n} pin"
        assert c["ckpt_rel"].startswith(f"runs/study6/rlood_cup_h10/train/{n}/ckpt/"), c["ckpt_rel"]
    return ck


def patch() -> None:
    """In memory (module docstring); idempotent."""
    Q.install()
    Q.load_pins = load_pins
    if AMEND_CODE[0] not in Q.OWN_CODE:
        Q.OWN_CODE = Q.OWN_CODE + AMEND_CODE


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    patch()
    if argv[:1] == ["--check-pins"]:
        assert len(argv) >= 3, "usage: --check-pins PINS NAME [NAME ...]"
        ck = load_pins(Path(argv[1]))
        miss = [n for n in argv[2:] if n not in ck]
        print(f"eval_s6rq_one --check-pins: {len(ck)} of 15 models pinned; " + (f"missing {miss}" if miss else "all requested pinned"))
        return 1 if miss else 0
    if argv == ["--analyze-smoke"]:
        import analyze_s6rq as A  # same eval_s6rq module object, so the patched load_pins is used
        return A.main(["--smoke"])
    Q.main(argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
