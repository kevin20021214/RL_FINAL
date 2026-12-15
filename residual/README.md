# Residual RL on a frozen SmolVLA (study 3)

This folder holds the residual RL code of study 3. A small SAC policy adds a correction to the joint targets of a frozen SmolVLA. The task and the simulator are the same as in the main repo: an SO-101 arm in Isaac Lab, 16 parallel envs, a decision every 16 sim steps.

The code is a copy of the research repo at commit `a3be7d6f`. The folder keeps the original layout because the scripts
find each other through paths relative to their own location. Portability changes are listed under
[Changes from the research repo](#changes-from-the-research-repo).

Note: This folder does not run inside the main RL_FINAL package. It uses its own copy of `src/t1rl/` (the frozen version that the study 3 runs used), and it needs the SmolVLA checkpoint and the Isaac Kit cache, which are not included.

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

## What is not included

- The SmolVLA checkpoint. The runners read `results/study2/jobs/s1_sft_n10/training/checkpoints/010000/pretrained_model` and check its sha256 against `results/study2/artifacts/selected_weak_sft.json`.
- The Isaac Kit cache (`cache/kit/`). Each run uses a fresh copy of it (`--kit`).
- The shell drivers that queued the runs on the lab machine (GPU ledger, retries, date limits). They hold machine-specific paths.
- The analysis scripts, the CPU tests, the run folders and the logs.
- Every evaluation set except the development placements.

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
T1RL_GPU=4 T1RL_SEED=1 T1RL_GATE_MODE=progressive \
T1RL_TRAINING_DISTRIBUTION=hard-f5b-union scripts/residual_when_gate_run.sh
```

The runner records the selected environment path, SHA-256, exact ranges, and whether frozen conditions are replayed in `config.yaml`. The default remains `original`, so prior Study3 commands and runs do not change. Blind test sets are not included.

## Changes from the research repo

The initial copy changed two machine-specific lines. This workspace also bundles the kinematic chain required by the IK:

| File | Line | Change |
|---|---|---|
| `results/study3/m1_screen/ik3.py` | 20 | `URDF` resolves to the bundled `assets/so101_kinematics.urdf`. |
| `results/study3/m1_screen/screen_m1.py` | 44 | `MAIN` is computed from the file location (the repo root) instead of an absolute path. |
