# Amendment 1 to DESIGN_rlood_cup_h10_20261218.md: order of the steps (2026-12-18)

## Request

The user, 2026-12-18, transcript `1e7b2fe6-127a-4227-8d99-c8ceb0917894.jsonl` line 11574, verbatim:

> 「跑完一個訓練先評估再跑下一個」

## What changes: only the order of the steps

Before (design, chain18): train all 15 models → pin all → evaluation smoke → all 32 evaluation shards → analysis.

Now, one model at a time, in the design's model order (Aq s1..5, then ALq s1..5, then AFq s1..5):

1. Train the model (`run_s6rq_train_shared.sh --arm X --seeds k`). It must pass `check_s6rq_train.py`, as before.
2. Pin that model (`pin_one_s6rq.py --group G --seed k`) into `CKPT_PINS_s6rq.json`, then commit the file.
3. Evaluate the model: both repeats (r1, r2), all modes of its group (`run_s6rq_eval_one.sh --group G --seeds k`).
4. Train the next model.

The base shards (`base_r1`, `base_r2`) run once, at any time.

The evaluation smoke is the same 4 smoke shards as before (base, Aq, ALq, AFq; seed 1, repeat 1, first 16 calibration
items). A model group's smoke shard needs that group's model 1, so the 4 shards run in pieces. Each group's smoke shard runs
once, before the first real evaluation of that group: base smoke before `base_r1`, Aq smoke after Aq s1 is pinned, ALq smoke
after ALq s1, AFq smoke after AFq s1. The new driver refuses a real evaluation of a group whose smoke shard is not complete.

New files (all in this folder, nothing frozen edited):

| File | What it does |
| :-- | :-- |
| `pin_one_s6rq.py` | Pins one model. It runs the frozen `pin_ckpts_s6rq.pins()` with its model list narrowed to that one model, so the checks and the checkpoint pick are the frozen ones. It keeps the entries of earlier models. It refuses to change an existing entry. |
| `eval_s6rq_one.py` | `eval_s6rq.py` that accepts a pins file with only the models pinned so far. The frozen `eval_s6rq.load_pins` requires all 15 models, so it would refuse every shard until the 15th model is trained. For each entry in the file, the same checks are applied. A model that is not in the file is refused. |
| `run_s6rq_eval_one.sh` | Same as `run_s6rq_eval_shared.sh`, but for one group and the listed seeds. Shards run through `eval_s6rq_one.py`. |
| `test_s6rq_amend1.py` | CPU tests of the three files above (output `test_s6rq_amend1_output.txt`). |

## What does not change

- Sections 2-5 of the design are unchanged: the same 15 models and training recipes, health check and stop rule, the same 240
  items, the same checkpoint rule (the first `step_*.pt` with 1,000,000 <= step < 1,050,000, tag p1000k), the same evaluator
  code path (`eval_s6rq.main` / `eval_s6rq.run`), modes, environment seeds, output folders, reading rules and analysis.
- After the 15th model: run the frozen `pin_ckpts_s6rq.py`. Its result must be identical, entry by entry, to the file that
  was built one model at a time. `pin_one_s6rq.py` writes the same text as the frozen writer (json indent 1, sorted keys), so
  the frozen script must report `unchanged`. If it refuses, stop and tell the user.
- The analysis is the frozen `analyze_s6rq.py`. It runs only when all 32 shards are complete. By then all 15 models are pinned
  and the frozen `load_pins` reads the full file.
- No model is dropped, rerun or reseeded. Training failure rule as before: `; stop`, no retry.

## Note on early results

Results of the first models are visible before the later models are trained. The training of every model is fixed by the
design and the committed code (recipe, seed, steps, checkpoint rule), so nothing can be adapted to these results. The reading
rules are applied only once, to all 32 shards, by the frozen analysis.

## Commands for one cycle (repo root, from a scratchpad chain script; never put a driver path on a live command line)

Arm ↔ group ↔ run name: arm `q` = group `Aq` = `Aq1000h_s<k>`; arm `Lq` = group `ALq` = `ALq1000h_s<k>`; arm `Fq` = group
`AFq` = `AFq1000h_s<k>`.

```bash
PY=$PY
D=results/study6/rlood_cup_h10
R=runs/study6/rlood_cup_h10
# once, any time: base (smoke first)
bash $D/run_s6rq_eval_one.sh --group base --smoke >> $R/eval_smoke/run_s6rq_eval_one_smoke.log 2>&1   # last line: "S6RQ eval-one smoke complete:"
bash $D/run_s6rq_eval_one.sh --group base         >> $R/eval/run_s6rq_eval_one.log 2>&1               # last line: "S6RQ eval-one complete:"
# one cycle, e.g. arm q, seed k
bash $D/run_s6rq_train_shared.sh --arm q --seeds k >> $R/train/run_s6rq_train_q.log 2>&1              # last line: "S6RQ train complete: arm q, seeds k, 1 run, 0 skipped"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY $D/pin_one_s6rq.py --group Aq --seed k              # prints "pin_one_s6rq: Aq1000h_s<k> pinned ... <n> of 15 models pinned"
git add -- $D/CKPT_PINS_s6rq.json && git commit -F <msg file> -- $D/CKPT_PINS_s6rq.json
bash $D/run_s6rq_eval_one.sh --group Aq --smoke    >> $R/eval_smoke/run_s6rq_eval_one_smoke.log 2>&1   # only when k = 1 (first model of the group)
bash $D/run_s6rq_eval_one.sh --group Aq --seeds k  >> $R/eval/run_s6rq_eval_one.log 2>&1               # last line: "S6RQ eval-one complete: group Aq, seeds k (...); analysis waits (N of 32 shards missing)"
# after AFq s5: the frozen pin script must say "unchanged"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 $PY $D/pin_ckpts_s6rq.py                                # "15 runs checked, 15 checkpoints pinned; ... unchanged"
```

The last evaluation cycle (AFq s5) ends with `...; analysis written` (the frozen `analyze_s6rq.py` ran). Any line that ends
in `; stop` ends the chain.
