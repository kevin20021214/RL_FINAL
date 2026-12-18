"""Study 6 far-cup training on 10 cm walls, amendment 3 (AMENDMENT_3_smoke_seed_20261218.md): eval_s6rq_one.py with the
smoke shard of a model group on model --smoke-seed k (default 1) instead of model 1, for the teammate's computer (seeds 3-5,
amendment 2). Run only via run_s6rq_eval_tm.sh.
In memory only, by the pattern of eval_s6wg.sj_run (frozen source, one literal replaced, compiled in the frozen module's
namespace; refused if the frozen source changed):
  - eval_s6rq.run   "(k, rep) == (1, 1)"          -> "(k, rep) == (SMOKE_SEED, 1)"
  - eval_s6rq.main  "(a.seed, a.rep) != (1, 1)"   -> "(a.seed, a.rep) != (SMOKE_SEED, 1)"
  - analyze_s6rq.smoke reads <model>_s<SMOKE_SEED>_r1 instead of _s1_r1 (base_r1 unchanged) with the same structural checks.
With --smoke-seed 1 (default) every check is the frozen one. Everything else: eval_s6rq_one (partial pins) and eval_s6rq.
Usage (repo root):
  shard (GPU, only via the driver): ... eval_s6rq_tm.py --smoke-seed 3 --group Aq --seed 3 --rep 1 --smoke --kit cache/kit_...
  CPU: eval_s6rq_tm.py --smoke-seed 3 --analyze-smoke
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import eval_s6rq_one as EW  # noqa: E402  (installs s6_guard)

import inspect  # noqa: E402

Q = EW.Q
AMEND_CODE = (f"{Q.D_REL}/AMENDMENT_3_smoke_seed_20261218.md", f"{Q.D_REL}/eval_s6rq_tm.py")


def lift(fn, *pairs):
    """fn's frozen source with each (old, new) literal replaced once, compiled in fn's module namespace."""
    src = inspect.getsource(fn)
    for old, new in pairs:
        assert src.count(old) == 1, f"{fn.__name__}: frozen source changed"
        src = src.replace(old, new)
    ns = {}
    exec(compile(src, fn.__code__.co_filename, "exec"), fn.__globals__, ns)  # noqa: S102
    return ns[fn.__name__]


FROZEN_RUN, FROZEN_MAIN = Q.run, Q.main
RUN = lift(FROZEN_RUN, ("(k, rep) == (1, 1)", "(k, rep) == (SMOKE_SEED, 1)"))
MAIN = lift(FROZEN_MAIN, ("(a.seed, a.rep) != (1, 1)", "(a.seed, a.rep) != (SMOKE_SEED, 1)"))


def patch(smoke_seed: int) -> None:
    assert smoke_seed in Q.SEEDS, smoke_seed
    EW.patch()
    Q.SMOKE_SEED, Q.run, Q.main = smoke_seed, RUN, MAIN  # MAIN calls run through Q's globals -> RUN
    if AMEND_CODE[0] not in Q.OWN_CODE:
        Q.OWN_CODE = Q.OWN_CODE + AMEND_CODE


def smoke_fn():
    """analyze_s6rq.smoke reading the smoke-seed model shards (call after patch)."""
    import analyze_s6rq as A

    A.SMOKE_SEED = Q.SMOKE_SEED
    return lift(A.smoke, ('E.name(g, 1)}_r1"', 'E.name(g, 1 if g == "base" else SMOKE_SEED)}_r1"'),
                ("read_shard(sdir, g, 1, 1,", "read_shard(sdir, g, SMOKE_SEED, 1,"))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    k = 1
    if argv[:1] == ["--smoke-seed"]:
        k = int(argv[1])
        argv = argv[2:]
    patch(k)
    if argv == ["--analyze-smoke"]:
        return smoke_fn()()
    return EW.main(argv)


if __name__ == "__main__":
    sys.exit(main())
