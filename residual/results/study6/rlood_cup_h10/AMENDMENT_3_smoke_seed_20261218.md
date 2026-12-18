# Amendment 3 to DESIGN_rlood_cup_h10_20261218.md: smoke shard on the teammate's computer (2026-12-18)

## Why

This is a technical consequence of Amendment 2 (`AMENDMENT_2_split_20261218.md`). It is not a new request from the user.
Under Amendment 2, the teammate's computer trains and evaluates only seeds 3, 4 and 5. The smoke shard of a model group uses
model 1 of that group (design section 4, `eval_s6rq.run`, `analyze_s6rq.smoke`, `run_s6rq_eval_one.sh`). Model 1 does not
exist on his computer. So every smoke shard and every model evaluation there would be refused.

## What changes

- On the teammate's computer, the smoke shard of each model group uses his first model of that group: seed 3, repeat 1, on
  the same 16 calibration items (first 16 of `calib_dev_h160.json`). It goes in the same folder
  (`runs/study6/rlood_cup_h10/eval_smoke/<model>_s3_r1`).
- A real evaluation of a group on his computer needs that seed-3 smoke shard to be complete (in place of the seed-1 shard).
- The base smoke shard (`base_r1`) does not change.

New files (nothing frozen is edited):

| File | What it does |
| :-- | :-- |
| `eval_s6rq_tm.py` | `eval_s6rq_one.py` with `--smoke-seed k`. In memory only, it replaces the literal seed 1 of the smoke checks in `eval_s6rq.run`, `eval_s6rq.main` and `analyze_s6rq.smoke` with k. The same structural checks run on the shard of model k. If the frozen source changes, it refuses to run. |
| `run_s6rq_eval_tm.sh` | `run_s6rq_eval_one.sh` with `--smoke-seed k` (default 1). Shards run through `eval_s6rq_tm.py`. |
| `test_s6rq_amend3.py` | CPU tests (output `test_s6rq_amend3_output.txt`). |

With the default `--smoke-seed 1`, every step is the same as `run_s6rq_eval_one.sh` (Amendment 1). This computer keeps using
`run_s6rq_eval_one.sh`.

## What does not change

Everything else: the design sections 2-5, Amendment 1 and Amendment 2. The smoke is a structural check only. It is not used
in any result, and the frozen `analyze_s6rq.py` reads only the 32 shards under `runs/study6/rlood_cup_h10/eval/`.

## Teammate's commands (example for group Aq)

```bash
bash results/study6/rlood_cup_h10/run_s6rq_eval_tm.sh --group base --smoke                       # once
bash results/study6/rlood_cup_h10/run_s6rq_eval_tm.sh --group base                               # once
bash results/study6/rlood_cup_h10/run_s6rq_eval_tm.sh --group Aq --smoke --smoke-seed 3          # after Aq s3 is pinned
bash results/study6/rlood_cup_h10/run_s6rq_eval_tm.sh --group Aq --seeds 3 --smoke-seed 3        # then s4, s5 the same way
```

Completion lines: `S6RQ eval-one smoke complete:` and `S6RQ eval-one complete:`. These are the same as Amendment 1.
