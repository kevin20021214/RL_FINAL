# Study 6: RL trains on far cups with a 10 cm wall, evaluation on near and far cups with a 10 cm wall (pre-registration, 2026-12-18)

This file fixes the training, the evaluation items, the evaluation and the reading rules before any GPU run. The drivers
start only when this file and the code they run are committed and identical to HEAD. Prefix `s6rq` (no other file in the
repo uses it). Nothing in an earlier folder is edited; the code here imports and wraps it.

The code comes in two parts. Part 1 (items and training: `make_items_s6rq.py`, `run_s6rq_items_shared.sh`,
`run_s6rq_train.py`, `check_s6rq_train.py`, `run_s6rq_train_shared.sh`, `test_s6rq_part1.py`) is committed with this file
and may start. Part 2 (`pin_ckpts_s6rq.py`, `eval_s6rq.py`, `run_s6rq_eval_shared.sh`, `analyze_s6rq.py`, `test_s6rq.py`)
implements sections 4 and 5 exactly as written here; it is committed before any evaluation.

## 1. Requests

User, 2026-12-18, transcript `1e7b2fe6-127a-4227-8d99-c8ceb0917894.jsonl` line 10929:

```text
---8<---
順帶一題 我要QADV-FLOOR跟DCP_LCB都要試看看
---8<---
```

Line 11006:

```text
---8<---
牆高固定在18cm 訓練時讓它看到的是4-14 我想看效果如何 然後杯子距離照舊
---8<---
```

Option answers, line 11011: scope 「全部改成新設定」 (three arms, 5 models each, all in the new setting); evaluation items
「新產生一份」 (a new item file).

Line 11062:

```text
---8<---
好吧 不然訓練的牆高也改成18cm
---8<---
```

Line 11191 (answer to the question whether training and evaluation walls should both be 10 cm instead of 18 cm):

```text
---8<---
好 改成10cm
---8<---
```

How this document reads the requests (the user can change any of it):

- Training: the wall is always 10 cm (line 11191 replaces the 18 cm of lines 11006 and 11062). Cups are far only (cup_x
  0.91-1.05 m), as in s6rc ("杯子距離照舊" = the cup split of s6rc stays).
- Three arms, 5 models each (seeds 1-5): progressive, DCP-LCB beta 0.5, QADV-floor (line 10929 asks for both teammate gates).
- Evaluation: a new item file with a 10 cm wall, 120 near + 120 far cups.
- The earlier plans of the day (seed-6 reseeds of s6rc, a QADV-floor arm with walls 4-20 cm, the 18 cm version of this
  design) are cancelled and not run.

What this experiment can show: the wall height is the same in training and in evaluation (10 cm, inside the 8-10 cm walls
of the demonstrations), so the only factor RL did not see is the cup position (the near cups). The base VLA already does
near cups fairly well at walls like this and far cups badly. Committed s6rc base runs (`runs/study6/rlood_cup/eval/
base_r1`, `base_r2`, tag `sft0`, items `rlood_cup_n240.json`), items with walls 8-11 cm, both repeats: near 34/50 = 68.0%,
far 5/80 = 6.2% (numbers only, to motivate; the rules use the new base runs on the new items). So rule 1a asks whether RL
trained on far cups damages the VLA's existing near-cup skill, and rules 2a / 2b ask whether the gates keep that skill.

## 2. Training

### 2.1 Arms

| Name | Recipe (unchanged except the two items below) |
| :-- | :-- |
| `Aq1000h_s1..5` | `A1000h` (`results/study6/highwall_train/run_s6h_train.py`, `patch_a1000`): progressive rule, residual always on after 100,000 steps |
| `ALq1000h_s1..5` | `AL1000h` (`results/study6/joint_whengate/run_s6wg_train.py` arm L): teammate DCP-LCB beta 0.5 training gate (SAC target critic, mu − 0.5 sigma > 0, else 20% coverage; progressive rule before 100,000 steps) |
| `AFq1000h_s1..5` | `AF1000h` (same file, arm F): teammate QADV-floor training gate (SAC target critic, mu > 0, else 20% coverage; progressive rule before 100,000 steps) |

The two changes, both in memory only (`run_s6rq_train.py`):

1. Wall height: `f5b_env.F5B["wall_height"] = (0.10, 0.10)`. Same mechanism as the 18 cm-only joint training
   (`results/study6/joint_wall18/run_s6w_train.py`, which sets `WALL18 = (0.18, 0.18)` the same way). The frozen reset draws
   `uniform(0.10, 0.10)` = 0.10 for every reset. Where the ranges live: the frozen default (0.04, 0.14) is `F5B` in
   `results/study4/gate1b_v3/f5b_env.py` line 22; `run_s6h_train._common` raises it to (0.04, 0.20) (`WALL_NEW`) for every
   A1000h / AL1000h / AF1000h run; our patch sets (0.10, 0.10) after that.
2. Cup position: `f5b_env.F5B["cup_x"] = (0.91, 1.05)` (far cups, cells 3-9), as `results/study6/rlood_cup/run_s6rc_train.py`.

Everything except the wall and the cups follows A1000h / AL1000h / AF1000h: same steps (1,000,000), progressive rule and
hand-over (100,000), checkpoints and dev evaluations every 50,000 steps. As in `joint_wall18`, the config keeps
`highwall_train: true` (set by `patch_a1000`) and adds a wall flag (`wall10_train: true` here, `wall18_train` there); we
also add `cup_far_train` (the s6rc value).

- Seeds by the frozen rule for seed k: training seed = environment seed = k (`run_s6a_train.main` takes k from the name's
  digit; `config` writes `seed` and `env_seed`; `make_env_f5b(16, k)`; runner seed k); gate random generator
  `default_rng([k, 5])` (`results/study3/m5/dsrl_x.py` line 84).
- `code_sha256` gets two more files (`run_s6rq_train.py`, this design). The CPU test compares `--config_only` key by key with
  `A1000h_s<k>` / `AL1000h_s<k>` / `AF1000h_s<k>` (k = 0-5): only names, paths, these two hashes,
  `training_conditions.f5b.wall_height`, `training_conditions.f5b.cup_x`, `wall10_train` and `cup_far_train` differ;
  `when_gate` is identical. It also compares `Aq1000h_s1..5` with the configs the `joint_wall18` runs `A1000w18_s1..5`
  wrote: besides names, paths, code hashes and git / python state, only the wall height (0.10 vs 0.18), the wall flag name,
  cup_x and `cup_far_train` differ.
- The dev evaluations every 50,000 steps stay on `f5b_dev_n120` (walls 4-14 cm, all cells): a health signal only, not
  compared and never used to choose a checkpoint.
- Output `runs/study6/rlood_cup_h10/train/<name>/`.

### 2.2 Smoke

`Aq1000h_s0`, `ALq1000h_s0`, `AFq1000h_s0`, 10,240 steps each (the frozen smoke rules; gated arms hand over at 5,120),
under `runs/study6/rlood_cup_h10/train_smoke/`.

### 2.3 Health check and stop rule

`check_s6rq_train.py` after every run (pass required): every item of `results/study6/rlood_cup/check_s6rc_train.py` with its
two high-wall items replaced by the two fixed-wall items of `results/study6/joint_wall18/check_s6w_train.py`, with 0.10 in
place of 0.18:

- the frozen `check_s6a_train` items, run under our patch: `check_s4b3.resets` counts every reset with a wall height or a cup
  outside the patched ranges as out of range (hard fail); KS test of cup_x against U(0.91, 1.05); bridge share 0;
- `wall10_config` (config `wall10_train` true and wall height [0.10, 0.10]); `wall_height_0p10` (every reset wall height in
  `logs/episodes.jsonl` within 5e-5 of 0.10, at least one reset);
- `cup_far_config` and `cup_far_resets` (no near cup, no bridge cup, at least one reset);
- `ckpt_1000k`; for ALq / AFq the training-gate items of `check_s6wg_train.gate_items` with the arm's letter and
  `buffer_off_rows_zero`.

Any failure: the driver writes a line ending in `; stop` and stops. No retry, no extra run, no model dropped.

## 3. New evaluation items (10 cm wall)

- 240 items = near 120 (cells 0, 1, 2: 40 each) + far 120 (cell 3: 18, cells 4-9: 17 each), as `rlood_cup_n240`.
- Wall height fixed at 0.10 m. All other fields from the frozen ranges (`freeze_s4b3.RANGES`: wall_y, cup clearance, cup_x by
  cell, 6 joint offsets), as `results/study6/fixed_wall/make_test_s6f.py` does for its fixed-wall file: the frozen context
  manager `make_test_s6f.fixed(100)` sets `RANGES["wall_height"] = [0.10, 0.10]` in memory (numpy `uniform(H, H)` returns H
  and still draws one number).
- Seed 47004: the first number after 47003 that no condition file under `results/` uses (scan of every JSON with
  `conditions` and `seed`; blind files not opened) and that no code list names. Used: Study 4 (41001-41004, 43001, 43002,
  43999, 44001-44003, 44999, 45001-45003, 45999), Study 5 (46001-46004), Study 6 (47001 blind set, 47002 18 cm fixed wall,
  47003 s6rc items).
- Pipeline = `make_items_s6rc.py` (imported; its constants and paths re-pointed in memory by `make_items_s6rq.bind()`):
  `cands` (CPU: 60 candidates per cell, 600; frozen reach check; overlap check) → `settle` (GPU, about 1 min, through
  `run_gpu_s6_shared.py`; frozen `settle_s4a` with the 0.10 m wall, then frozen `check_settle_s4a.py`) → `freeze` (CPU: per
  cell the first 40 candidates in id order that are settle-feasible and reachable, then the first TARGET of those; a cell
  short of 40 is refused and nothing is written). The feasibility filter is the same as `make_test_s6f` and s6rc: settle at
  the item's own wall (cup moved > 5 mm or an early end → not usable) and grasp-point reach (`workspace_ok`); no other filter.
- Overlap (frozen `conds_s6.overlap_target`, same stop rule): the open f5b sets, the four calibration files `calib_dev_h*`,
  plus the 18 cm fixed-wall test items `fixwall_test_h180_n240.json` and the s6rc items `rlood_cup_n240.json` (sha256 checked
  against their index files). Stop on any identical item, identical joint offsets, identical (wall_y, wall_height) pair or
  any pair with all 10 numbers within 1 mm / 1 mrad. near_geometry is recorded, not a stop.
- Candidates file sha256 (two CPU runs in scratch folders, identical):
  `63e07088e9a864ca1758e90a02179fdceba1cee724a570aacee8594a361e9ce2`. Reach: workspace_ok 600/600; same-pose (recorded, not
  a filter) cell 0 32/60, cell 1 49/60, cell 2 58/60, others 60/60; overlap 0 exact, 0 near_full, 0 near_geometry.
- Output `conds/rlood_h10_n240.json` (0o444), `conds/rlood_h10_sha256.json`, `conds/rlood_h10_freeze_summary.json`. The item
  sha256 is known only after settle and freeze; the reviewer writes it into the run notes and commits the three files
  before any evaluation.
- If a cell has fewer than 40 usable candidates of 60, freeze refuses and the driver stops; then the user decides (more
  candidates per cell is a design change).

## 4. Evaluation

Each model: checkpoint p1000k (pinned in `CKPT_PINS_s6rq.json` by `pin_ckpts_s6rq.py` after all training: the first
`step_*.pt` with 1,000,000 <= step < 1,050,000; the reviewer commits it before the evaluation), deterministic actor, 2
repeats, environment seed r1 = k, r2 = 100 + k (`eval_s6j.env_seed`, as s6rc). Success = strict success.

| Group | Models | Modes |
| :-- | :-- | :-- |
| `Aq` | `Aq1000h_s1..5` | always_on, res_off, lcb05 |
| `ALq` | `ALq1000h_s1..5` | always_on, res_off, lcb05, native (arm L: mu − 0.5 sigma > 0 on the SAC target critic, ddof 0, no coverage) |
| `AFq` | `AFq1000h_s1..5` | always_on, res_off, lcb05, native (arm F: mu > 0 on the SAC target critic, ddof 0, no coverage) |
| `base` | frozen VLA, zero noise, zero residual (`eval_s6t.run_part6a`, tag `sft0`), env seed 1 / 101 | sft0 |

No other control group. Classes as `eval_s6rc`: `eval_s6ro.gate_cls` (res_off) over `eval_s6wg.gate_cls_for(arm)` (native)
or over the frozen `JointGateM6` (Aq); always_on and lcb05 are the frozen paths. `eval_s6rq.py` repeats the shard body of
`eval_s6rc.run` with our items, pins and arms. Output `runs/study6/rlood_cup_h10/eval/<model>_r<r>/`, `base_r<r>/`.
32 shards: base 2, then each group 5 models × 2 repeats.

Smoke: `--smoke` runs one shard per group (seed 1, repeat 1) on the first 16 items of `calib_dev_h160.json` (never the new
items).

## 5. Reading rules (written before any run)

Unit = one model. Its rate in a zone = strict successes / (items of the zone × 2 repeats); near and far are 240 episodes
each. Descriptive, uncorrected. Same words and tests as s6rc section 5:

- Two groups of 5 independent trainings: Welch 95% interval; interval excludes 0 → 「有差別（正）」/「有差別（負）」, else
  「看不出差別」.
- Two modes of one model: paired, 95% t interval (4 degrees of freedom); interval excludes 0 and at least 4 of the 5 models
  share the mean's sign → 「有效果（正）」/「有效果（負）」, else 「看不出效果」.

Rules, near cups only (per arm Aq, ALq, AFq unless stated):

- 1a: always_on − base VLA. Per model rate minus the pooled base rate (2 repeats, constant); one-sample t, 4 df; interval
  excludes 0 and >= 4 of 5 same sign → 「有差別（正/負）」, else 「看不出差別」. 「有差別（負）」 = RL trained on far cups
  damaged the VLA's near-cup skill. The base rate's own sampling error is not included.
- 1b: always_on − res_off (paired) → 有效果 / 看不出效果.
- 2a: native − always_on (paired; ALq and AFq): does the arm's own gate keep the near-cup skill?
- 2b: lcb05 − always_on (paired).
- 3a: ALq − Aq, both always on (Welch) → 有差別 / 看不出差別.
- 3b: AFq − Aq, both always on (Welch).

Numbers only: the same comparisons on the far cups and on all 240 items; per mode and zone the per-model rates with mean,
sample std (n−1) and population std (n); each other mode minus always_on; every group minus base; per-cell counts; the
residual-on share at evaluation (lcb05, native) by zone; the training residual-on share after the bootstrap phase per model
(from `logs/train_gate.jsonl` rows whose phase is not `bootstrap`; mean ± sample std; Aq is 100% by recipe); the number of
models below 5% of the 240 items, always on. Such models stay in every result. No model is dropped, rerun or reseeded
without a new request.

## 6. Order and GPU time

One GPU job at a time.

1. Items: `run_s6rq_items_shared.sh` (cands → settle → freeze); the reviewer commits the item file, index and summary.
2. Training smokes: `run_s6rq_train_shared.sh --arm q --smoke`, `--arm Lq --smoke`, `--arm Fq --smoke`.
3. Training: `--arm q`, `--arm Lq`, `--arm Fq` (5 models each, 15 in all).
4. Part 2 committed; `pin_ckpts_s6rq.py`; the reviewer commits `CKPT_PINS_s6rq.json`.
5. Eval smoke (`--group all --smoke`), then `run_s6rq_eval_shared.sh --group all` (32 shards).
6. The driver ends with `analyze_s6rq.py` → `runs/study6/rlood_cup_h10/analysis_s6rq.json`, `report_s6rq_fragment.md`.

Estimates from the s6rc logs (`results/study6/rlood_cup/results/log_train_Lo.txt`, `log_eval.txt`; walls 4-14 cm there):
a training about 77-82 min; a shard of 240 items about 4.5 min with 1 mode, 13 min with 3 modes, 17.5 min with 4 modes.

| Item | Estimate |
| :-- | :-- |
| Items: settle | about 1 min |
| Training smokes, 3 | about 45 min |
| Training, 15 × about 78 min | about 19.5 h |
| Eval smoke, 4 groups | about 20 min |
| Eval base, 2 shards | about 9 min |
| Eval Aq, 10 shards × 3 modes | about 2.2 h |
| Eval ALq, 10 shards × 4 modes | about 2.9 h |
| Eval AFq, 10 shards × 4 modes | about 2.9 h |
| **Eval, 32 shards** | **about 8.1 h** |
| **Total** | **about 28.5 h** |

## 7. Limits

- The new items are used once here; they are not a blind set.
- The base rate has only 2 repeats (240 near episodes); 1a treats it as a constant.
- The base reference in section 1 (near 68.0%, far 6.2%) comes from few episodes (50 near, 80 far) of other items; it only
  motivates the question.
- 5 trainings per arm; models of one group can differ a lot.
- Near cups differ from far cups only in cup position; walls, joint offsets and clearances have the same distribution.
- The critic reads privileged simulator state (true wall position and height); the gates are simulator diagnostics.
- The base SmolVLA saw only 8-10 cm walls and is not retrained.
- The GPU may be shared with another project (`results/study6/common/GPU_SHARING_20261211.md`); shared jobs go in the run notes.

## 8. Files (this folder)

Part 1:

- `DESIGN_rlood_cup_h10_20261218.md` (this file)
- `make_items_s6rq.py`: items `cands | freeze | settle --kit K`, `load_items()` for the evaluation
- `run_s6rq_items_shared.sh`: items driver (cands → settle → freeze), `[--dry-run DIR]`
- `run_s6rq_train.py`: training wrapper (`Aq1000h_s<k>`, `ALq1000h_s<k>`, `AFq1000h_s<k>`)
- `check_s6rq_train.py`: health check → `<run>/check_s6rq_train.json`
- `run_s6rq_train_shared.sh`: training driver, `--arm q|Lq|Fq [--seeds 1,2,3,4,5] [--smoke] [--dry-run DIR]`
- `test_s6rq_part1.py`, `test_s6rq_part1_output.txt`: CPU tests of part 1

Part 2:

- `pin_ckpts_s6rq.py`: → `CKPT_PINS_s6rq.json`
- `eval_s6rq.py`: one evaluation shard, `--group base|Aq|ALq|AFq --seed k --rep r [--smoke] --kit K`
- `run_s6rq_eval_shared.sh`: evaluation driver, `--group base|Aq|ALq|AFq|all [--smoke] [--dry-run DIR]`
- `analyze_s6rq.py`: `[--smoke]` → `runs/study6/rlood_cup_h10/analysis_s6rq.json`, `report_s6rq_fragment.md`
- `test_s6rq.py`, `test_s6rq_output.txt`: CPU tests of part 2 (and part 1 again)
