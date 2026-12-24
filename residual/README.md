# Residual RL on a frozen SmolVLA (study 3)

This folder holds the residual RL code of study 3. A small SAC policy adds a correction to the joint targets of a frozen SmolVLA. The task and the simulator are the same as in the main repo: an SO-101 arm in Isaac Lab, 16 parallel envs, a decision every 16 sim steps.

The code is a copy of the research repo at commit `a3be7d6f`. The folder keeps the original layout because the scripts
find each other through paths relative to their own location. Portability changes are listed under
[Changes from the research repo](#changes-from-the-research-repo).

Note: This folder does not run inside the main RL_FINAL package. It uses its own copy of `src/t1rl/` (the frozen version that the study 3 runs used), and it needs the SmolVLA checkpoint and the Isaac Kit cache, which are not included.

## Reproducibility contract

Run the repository-level preflight before any GPU job:

```sh
cd ..
python scripts/check_reproducibility.py --require-assets
```

The preflight verifies canonical launcher paths, frozen condition/config hashes, the locked Study 4–6 SFT checkpoint,
and the full calibration URDF. `src/t1rl/` in this directory is an intentional frozen research snapshot; it must not be
silently replaced by the root package even when files look duplicated.

The public launch interface is Python-first; invoke it from the repository root after activating `env_isaaclab`:

| Experiment | Command from the repository root |
|---|---|
| One gate smoke | `python -m experiments.run_when_gate --gate qadv_floor --seeds 1 --gpu 0 --smoke-steps 2048 --execute` |
| QADV-floor or DCP-LCB, 1M × 5 seeds | `python -m experiments.run_when_gate --gate <qadv_floor\|dcp_lcb> --seeds 1 2 3 4 5 --gpu 0 --target 1000000 --execute` |
| Hard-union training | Add `--training-distribution hard-f5b-union`; invoke once for each gate |
| Native or RL-unseen evaluation | `python -m experiments.evaluate_when_gate --help` |
| Study 6 10 cm/far-only training and evaluation | Follow `results/study6/rlood_cup_h10/README_teammate.md` |

The current Hard-union RL-unseen evaluation input is only
`results/study6/rlood_cup/conds/rlood_cup_n240.json` (SHA256
`cdc4b0ded6ffe38b99fe01509fb7de992ef313cd07972fafe564de6421e96419`). A loose
`residual/rlood_cup_n240.json` from an older generation has a different hash and must not be substituted.

Generated data has one role per location:

- `runs/`: training/evaluation artifacts and checkpoints; resumable, not source.
- `cache/`: Isaac Kit and temporary caches; rebuildable, not source.
- `../docs/figures/`: generated plots/tables.
- `results/**/conds/`: frozen condition sets that are source inputs and must retain their hashes.
- `results/**/DESIGN*.md`, `README*.md`, and analyzers: protocol/provenance source that must remain with the code.

Machine-specific queue scripts are intentionally not part of the public interface. Historical tracked wrappers inside
frozen study directories remain only for provenance.

## How the residual works

SmolVLA gives a chunk of 50 joint targets for 6 joints. The robot executes the first 16 targets. The residual changes joints 0–4 of those 16 targets. The gripper (joint 5) and targets 16–49 stay as SmolVLA gives them.

| Version | Actor output | Correction at step t (t = 0..15), joint j (0..4) | Target entropy |
|---|---|---|---|
| Baseline (`RONLY`) | 5 numbers a | raw[t, j] + 0.20 · a[j] / 1.5 (the same correction on all 16 steps) | −2.5 |
| Smooth (`CHUNKLIN`) | 10 numbers: start[5], end[5] | raw[t, j] + 0.20 · ((1 − t/15) · start[j] + (t/15) · end[j]) / 1.5 | −5 |
| Free (`CHUNK80`) | 80 numbers, step-major (a[5t + j]) | raw[t, j] + 0.20 · a[5t + j] / 1.5 | −40 |

All versions use these settings:

- The actor output is 1.5 · tanh(·), so every correction is within ±0.20 rad.
- The SmolVLA flow-matching noise is exact zeros.
- The output layer of the actor starts at zero, so step 0 executes exactly the SmolVLA targets.
- The critic takes the actor's numbers (5, 10 or 80), not the executed targets.
- During training, a progressive gate turns the residual on with probability ε = min(1, env_steps / 100,000), one draw per env per decision. When the gate is off, the robot executes the SmolVLA targets and the replay stores a = 0. Evaluation always applies the residual.
- Reward R0 (success only), 600,000 env steps, a development evaluation every 50,000 steps.

## Layout

| Path | What it is |
|---|---|
| `results/study3/ronly/dsrl_ronly.py` | Baseline trainer `DSRLRonly`: the 5-number residual, noise fixed to zero |
| `results/study3/ronly/run_ronly.py` | One training run of the baseline (seeds 1–3) |
| `results/study3/ronly/eval_ronly.py`, `check_run_ronly.py` | Evaluation wrapper and health check of a baseline run |
| `results/study3/chunk/chunk_map.py` | The mapping from actor output to executed targets (numpy only) |
| `results/study3/chunk/dsrl_chunk.py` | Chunked trainer `DSRLChunk` (`CHUNK80` or `CHUNKLIN`), a subclass of `DSRLRonly` |
| `results/study3/chunk/run_chunk.py`, `eval_chunk.py`, `check_run_chunk.py` | Training run (seed 1), evaluation wrapper and health check of the chunked versions |
| `results/study3/chunk_s23/run_chunk_s23.py`, `eval_chunk_s23.py`, `check_run_chunk_s23.py` | The same for `CHUNKLIN` seeds 1–3 (the seed comes from the run name) |
| `results/study3/m5/dsrl_x.py`, `run_m5.py` | The layer below: the residual action path (`apply_res`), the gate, and the run setup |
| `results/study3/m6/dsrl_m6.py`, `run_m6.py`, `eval_final_m6.py`, `check_run_m6.py` | The layer below that: the trainer base, the runner constants, the evaluation runner |
| `results/study3/m1_screen/ik3.py`, `screen_m1.py` | Forward kinematics of the SO-101 (used for the tool-point logs) and the Isaac launch helpers |
| `assets/so101_kinematics.urdf` | Kinematics-only extract of the official SO-101 new-calibration URDF used by `ik3.py` |
| `src/t1rl/` | The frozen package: env, SmolVLA client and server, SAC, replay buffer, DSRL loop |
| `configs/` | `sac.yaml` (SAC settings), `env.yaml`, `arms/R0.yaml` (reward), and the other arms |
| `scripts/env_sim.sh`, `scripts/env_vla.sh` | Wrappers that activate the Isaac Lab env and the LeRobot env |
| `results/study3/m5/dev_conds.json` | The 120 development placements (groups A, B′, C, D) |
| `results/study4/conds/f5b_dev_n120.json` | The 120 development placements of the harder set (study 4, 10 distance cells) |
| `results/study4/cells_summary.py` | Prints the success for each distance cell from evaluation files |
| `results/study4/gate1b_v3/f5b_env.py` | The training reset with the wider cup range of study 4 (`make_env_f5b`) |
| `results/study6/conds/f5b_dev_h180_n120.json` | The same 120 placements with every wall at 0.18 m (study 6, fixed-wall evaluation) |
| `results/study6/conds/fixwall_test_h180_n240.json` | The fixed-wall test set: 240 new placements with every wall at 0.18 m |
| `results/study6/fixed_wall_results_20261211.md` | Results of the fixed-wall evaluation from the research repo (in Chinese) |

## What is not included

- The SmolVLA checkpoint. The runners read `results/study2/jobs/s1_sft_n10/training/checkpoints/010000/pretrained_model` and check its sha256 against `results/study2/artifacts/selected_weak_sft.json`.
- The Isaac Kit cache (`cache/kit/`). Each run uses a fresh copy of it (`--kit`).
- One-off lab queue/recovery scripts (GPU ledger, retries, date limits). A few frozen Study 6 wrappers remain for
  provenance, but they are not the public launch interface.
- Generated run folders and logs. Reusable analysis scripts and CPU tests live at the repository root.
- Every evaluation set except the development placements and the fixed-wall test set of study 6.

The exact weak 10-demo and locked 100-demo checkpoints must be copied from the separately distributed artifact bundle.
There is no complete fine-tuning recipe in this checkout because the selected LeRobot datasets and SmolVLA base weights
are not included. The recorded `train_config.json` is useful for training a replacement policy only after those external
inputs are supplied; replacement weights are not interchangeable with the hash-pinned research checkpoints.

## How to run one training run

Before you start, put the SmolVLA checkpoint and its artifact file at the paths above. The SO-101 kinematic chain used by
`ik3.py` is bundled under `assets/`; no machine-local URDF path is required.

1. Make a fresh copy of the Isaac Kit cache:

   ```bash
   mkdir -p cache/kit_chunklin_s1 && cp -a cache/kit/cache cache/kit/data cache/kit_chunklin_s1/
   ```

2. Run the smooth version, seed 1, from the folder that holds this README:

   ```bash
   scripts/env_sim.sh python results/study3/chunk/run_chunk.py --name CHUNKLIN-R0_s1 \
       --run_dir runs/study3/chunk/CHUNKLIN-R0_s1 --kit cache/kit_chunklin_s1
   ```

   The run writes `config.yaml`, `status.json`, `logs/` and `eval/` into the run folder.

3. Check the run:

   ```bash
   scripts/env_sim.sh python results/study3/chunk/check_run_chunk.py runs/study3/chunk/CHUNKLIN-R0_s1
   ```

   Exit code 0 means pass, 3 means the run crashed or stopped, and 4 means a non-finite value or a mismatch.

To run the baseline, use `results/study3/ronly/run_ronly.py --name RONLY-R0_s1` with the same `--run_dir` and `--kit` arguments. For seeds 2 and 3 of the smooth version, use `results/study3/chunk_s23/run_chunk_s23.py`.

## Harder evaluation set (study 4)

Study 4 uses a harder evaluation set. The cup is farther from the robot, and the wall height has a larger range. The scores are much lower on this set than on the study 3 sets.

| | Study 3 development set | Study 4 development set |
|---|---|---|
| File | `results/study3/m5/dev_conds.json` | `results/study4/conds/f5b_dev_n120.json` |
| Cup distance `cup_x` | 0.79–0.95 m | 0.83–1.05 m |
| Wall height | 0.05–0.13 m | 0.04–0.14 m |
| Placements | 120 in 4 groups | 120 in 10 distance cells, 12 for each cell |

Each placement has a `cell` (0–9) and a `zone`. Cells 0–2 are the `inner` zone (0.83–0.89 m). Cells 3–9 are the `outer` zone (0.91–1.05 m). There are no placements between 0.89 m and 0.91 m.

The file is a copy from the research repo (sha256 `23fcb2fc5eed35cb322680836818042ffd5052bcc4f5a95a2bd59fb7872a9718`).

### How to evaluate a run on the harder set

The evaluation scripts put each object at the position that the file gives. Thus the same scripts work, and only the `--sets` argument changes.

1. Make a fresh copy of the Isaac Kit cache:

   ```bash
   mkdir -p cache/kit_f5b_eval && cp -a cache/kit/cache cache/kit/data cache/kit_f5b_eval/
   ```

2. Evaluate the checkpoints of a baseline run:

   ```bash
   scripts/env_sim.sh python results/study3/ronly/eval_ronly.py --run_dir runs/study3/ronly/RONLY-R0_s1 \
       --name RONLY-R0_s1 --out runs/study4/f5b_eval/RONLY-R0_s1 --kit cache/kit_f5b_eval \
       --steps 500000,550000,600000 --sets f5b=results/study4/conds/f5b_dev_n120.json --env_seed 0
   ```

   The script writes one `eval_<step>.json` for each checkpoint into `runs/study4/f5b_eval/RONLY-R0_s1/f5b/eval/`.

3. Print the success for each distance cell:

   ```bash
   python results/study4/cells_summary.py results/study4/conds/f5b_dev_n120.json \
       runs/study4/f5b_eval/RONLY-R0_s1/f5b/eval/eval_*.json
   ```

   The table shows the strict successes for each cell, for each zone, and for all placements.

Note: Step 2 was not run in this copy of the repo. The research repo evaluates this set with the same frozen `evaluate` function. Step 3 was tested on evaluation files of the research repo.

### Scores of the research runs

These numbers come from the research repo. The runs use a different SmolVLA checkpoint, and their training uses the wider cup range. Do not expect the same numbers from the runs in this folder.

| `cup_x` (m) | Zone | Frozen SmolVLA (5 seeds, step 0) | 5-number residual (5 seeds, 500k–600k) |
|---|---|---|---|
| 0.83–0.85 | inner | 49/60 (81.7%) | 124/180 (68.9%) |
| 0.85–0.87 | inner | 34/60 (56.7%) | 129/180 (71.7%) |
| 0.87–0.89 | inner | 39/60 (65.0%) | 123/180 (68.3%) |
| 0.91–0.93 | outer | 5/60 (8.3%) | 110/180 (61.1%) |
| 0.93–0.95 | outer | 0/60 (0.0%) | 124/180 (68.9%) |
| 0.95–0.97 | outer | 0/60 (0.0%) | 104/180 (57.8%) |
| 0.97–0.99 | outer | 0/60 (0.0%) | 80/180 (44.4%) |
| 0.99–1.01 | outer | 0/60 (0.0%) | 59/180 (32.8%) |
| 1.01–1.03 | outer | 0/60 (0.0%) | 10/180 (5.6%) |
| 1.03–1.05 | outer | 0/60 (0.0%) | 0/180 (0.0%) |
| All | | 127/600 (21.2%) | 863/1800 (47.9%) |

The two farthest cells (1.01–1.05 m) are almost never solved. An inverse-kinematics check shows that the gripper tip can reach the grasp point in every cell. No test shows that the full task is possible in these two cells. Read the scores of these cells as a floor, not as a difference between methods.

### Hard-union training environment

`configs/env_hard_f5b.yaml` is an opt-in training reset distribution. It keeps the original training support and extends it enough to contain all 120 F5-BRIDGE conditions:

| Reset variable | Original training | Hard-union training |
|---|---:|---:|
| `wall_y` | `[-0.21,-0.17]` | `[-0.215,-0.165]` |
| `wall_height` | `[0.05,0.13]` | `[0.04,0.14]` |
| `cup_x` | `[0.79,0.95]` | `[0.79,1.05]` |
| `cup_clearance` | `[0.05,0.13]` | `[0.05,0.14]` |
| six joint offsets | `[-0.1,0.1]` each | unchanged |

Every variable is sampled independently from a continuous uniform distribution at reset. Therefore, the frozen 120 placements are inside the training support, but they are not replayed as a finite lookup table and exact duplicates have probability zero. This distinction prevents accidental memorization of the evaluation list while still training on its harder geometric regime.

Select it with `T1RL_TRAINING_DISTRIBUTION=hard-f5b-union`. Hard runs receive separate names containing `HARD-F5B`, write below `runs/study4/hard_f5b_training/`, and use the F5-BRIDGE set for native checkpoint evaluation. For example:

```bash
python -m experiments.run_when_gate --gate progressive --seeds 1 --gpu 4 \
  --training-distribution hard-f5b-union --target 1000000 --execute
```

The runner records the selected environment path, SHA-256, exact ranges, and whether frozen conditions are replayed in `config.yaml`. The default remains `original`, so prior Study3 commands and runs do not change. Blind test sets are not included.
This folder does not include the blind test sets.

### Training reset for the wider cup range

The study 3 runners train with the env default ranges. The file `results/study4/gate1b_v3/f5b_env.py` has the training reset of study 4. The dict `F5B` in the file holds the ranges:

| Value | Range |
|---|---|
| Cup distance `cup_x` | 0.83–1.05 m (continuous, no gap) |
| Wall height `wall_height` | 0.04–0.14 m |
| Wall position `wall_y` | −0.215 to −0.165 m |
| Distance from the cup to the wall `cup_clearance` | 0.05–0.14 m |

The function `make_env_f5b(n_env, seed)` makes the env with these ranges. It does not change a file under `src/` or `configs/`.

To train a runner with these ranges, do this:

1. Add the folder of the file to `sys.path` in the runner.

   ```python
   sys.path.insert(0, "results/study4/gate1b_v3")
   from f5b_env import make_env_f5b
   ```

2. Replace the call `D.make_env(n_env, seed)` in the runner with `make_env_f5b(n_env, seed)`.

Note: The runners in this folder do not use this file. The study 4 runners of the research repo are not in this folder.

## Fixed 18 cm wall evaluation (study 6)

The earlier evaluation sets use a random wall height for each placement. A reviewer of the project asked for an evaluation with one wall height for all placements. The wall must be high enough to decrease the success. Study 6 adds this evaluation. The cameras and the models do not change.

| | Study 4 development set | Fixed-wall development set |
|---|---|---|
| File | `results/study4/conds/f5b_dev_n120.json` | `results/study6/conds/f5b_dev_h180_n120.json` |
| Wall height | 0.04–0.14 m, random | 0.18 m for every placement |
| Cup distance `cup_x` | 0.83–1.05 m | The same values |
| Placements | 120 in 10 distance cells | The same 120 placements |

The fixed-wall file is the study 4 file with one change: each `wall_height` is 0.18. All other values are the same. The file is a copy from the research repo (sha256 `48d55415cfa5d127fb3a66b69c582d728c85e4ba4d3be21b1e41922079bdfca0`).

Note: 0.18 m is higher than every wall in the training. The training of the research runs uses 0.04–0.14 m. The demonstrations of the SmolVLA checkpoint use 0.08–0.10 m.

### Why the wall is 0.18 m

The target was a success of 50–60% for the joint model (DSRL noise and residual in one policy, 900k steps). The research repo measured this model on the 120 development placements at four wall heights. Each number is the sum of 5 seeds.

| Wall height | Joint model, 900k steps | Joint model, 600k steps |
|---|---|---|
| 0.14 m | 452/600 (75.3%) | 274/600 (45.7%) |
| 0.16 m | 422/600 (70.3%) | 249/600 (41.5%) |
| 0.18 m | 348/600 (58.0%) | 216/600 (36.0%) |
| 0.20 m | 266/600 (44.3%) | 163/600 (27.2%) |

The wall mesh is 0.20 m high. Thus 0.20 m is the maximum wall height without a change to the scene.

### How to evaluate a run on the fixed-wall set

Use the steps of the section "How to evaluate a run on the harder set". Change only the `--sets` argument and the output folder:

```bash
scripts/env_sim.sh python results/study3/ronly/eval_ronly.py --run_dir runs/study3/ronly/RONLY-R0_s1 \
    --name RONLY-R0_s1 --out runs/study6/h180_eval/RONLY-R0_s1 --kit cache/kit_h180_eval \
    --steps 500000,550000,600000 --sets h180=results/study6/conds/f5b_dev_h180_n120.json --env_seed 0
```

Then print the success for each distance cell:

```bash
python results/study4/cells_summary.py results/study6/conds/f5b_dev_h180_n120.json \
    runs/study6/h180_eval/RONLY-R0_s1/h180/eval/eval_*.json
```

Note: These commands were not run in this copy of the repo. The research repo evaluates the same file with the same frozen `evaluate` function.

### Scores of the research runs

The research repo also made a test set of 240 new placements with the 0.18 m wall: `results/study6/conds/fixwall_test_h180_n240.json` (sha256 `bd5467f600c28780afa7656fc93b83380271a99e046b05c4262221b14fca057a`). The test set has 72 placements in the inner zone and 168 in the outer zone, 24 for each distance cell. This table shows the scores on that test set (5 seeds for each row, 1200 episodes).

To evaluate a run on the test set, use the commands above with `--sets h180test=results/study6/conds/fixwall_test_h180_n240.json`.

Caution: Do not use the test set to train a model, to select a checkpoint, or to tune a setting. Use the development set for that work. The scores in this table are a fair comparison only if the test set stays unseen.

| Method | All | Inner zone | Outer zone |
|---|---|---|---|
| Frozen SmolVLA | 24/1200 (2.0%) | 6.1% | 0.2% |
| Joint model, 900k steps | 673/1200 (56.1%) | 72.8% | 48.9% |
| Joint model, 600k steps | 422/1200 (35.2%) | 59.7% | 24.6% |
| 5-number residual, 600k steps | 366/1200 (30.5%) | 45.0% | 24.3% |
| Two-stage model (DSRL, then residual), 600k steps | 366/1200 (30.5%) | 52.2% | 21.2% |

`results/study6/fixed_wall_results_20261211.md` gives the full results in Chinese: the scores for each seed and each distance cell, and the comparison of the critic gate in training with the critic gate in evaluation.

Read the scores with these limits:

- No model saw a 0.18 m wall in training.
- The wall height was selected with the score of the joint model at 900k steps. Thus the 56.1% of this model is a result of the selection.
- A second evaluation of the same model with the same settings can change the result by approximately 10 episodes in 240.
- No scripted solution completed the task with the 0.18 m wall. In the farthest cell (1.03–1.05 m), no method has a success.
- These runs use code of studies 4 to 6, which is not in this folder. Do not expect the same numbers from the runs in this folder.

## Changes from the research repo

The initial copy changed two machine-specific lines. This workspace also bundles the kinematic chain required by the IK:

| File | Line | Change |
|---|---|---|
| `results/study3/m1_screen/ik3.py` | 20 | `URDF` resolves to the bundled `assets/so101_kinematics.urdf`. |
| `results/study3/m1_screen/screen_m1.py` | 44 | `MAIN` is computed from the file location (the repo root) instead of an absolute path. |

The file `results/study4/gate1b_v3/f5b_env.py` has a shorter module docstring. The docstring of the research repo refers to files that are not in this folder. The code below the docstring is the same.

## Study 6 s6rq (branch `study6-rlood-h10`)

This branch adds the s6rq experiment (10 cm wall, RL on far cups only) and the study 4-6 code that it imports.
The files are copies of the research repo at commit `30a621ba9`, in the same layout.
The steps for the teammate are in `results/study6/rlood_cup_h10/README_teammate.md` (in Chinese).

Changes from the research repo on this branch:

| File | Change |
|---|---|
| `src/t1rl/frozen.py` | The repo root can be `MAIN/residual` (the same change as on the `When-gate` branch). |
| `scripts/env_sim.sh` | `T1RL_HF_HOME` sets `HF_HOME` (the same change as on the `When-gate` branch). |
| The three `run_s6rq_*.sh` drivers | The repo root comes from the driver location. `PY` and `CONDA_BIN` come from the environment. |
| `results/study3/m1_screen/run_gpu.py` | `MAIN` is the repo root, computed from the file location. |
| `results/study6/common/urdf_s6.py`, `results/study5/phase2_test/eval_s5t.py` | The URDF path comes from `SO101_URDF`. |
| `results/study6/common/s6_guard.py`, `results/study5/common/s5_guard.py` | The exempt library folders are the folders of the running Python. |
| Other files | Absolute paths of the lab machine in comments, docstrings and test outputs are replaced by placeholders. |
| `assets`, `fixtures` | Symlinks to the folders at the root of RL_FINAL. |
| `run_state/gpu.lock` | An empty lock file. The launcher opens it read-only. |

The settings of the training and of the evaluation do not change.

