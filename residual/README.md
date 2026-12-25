# Residual RL and critic gate on a frozen SmolVLA

This folder holds two groups of experiments:

- **SO-101 Bench:** RL on a new object, with a critic gate at test time. This is the main experiment.
- **Cup task:** residual RL, two-stage models and joint models on the cup-over-wall task of the root README (`results/study3` to `results/study6`).

Keep the folder layout. The scripts find each other through paths relative to their own location.
Run every command below from this folder.

Note: This folder does not run inside the root package. It uses its own copy of `src/t1rl/`.

## Critic gate on SO-101 Bench

`scripts/reproduce_bench_gate.sh` runs all steps. A step whose output folder exists is skipped.

| Step | Code | Output in `runs/bench_bin1/` |
|---|---|---|
| Train SmolVLA on the demonstrations and select the checkpoint | `results/bench_bin1/` | `bc/`, `base/` |
| RL stage 1 on the toothbrush: DSRL noise and joint residual in one SAC policy | `results/bench_joint2/` | `toothbrush/joint2_s1/` |
| Train the position network, record the teacher and teach the actor | `results/bench_joint3/` | `toothbrush/teacher/`, `pose_head.pt`, `taught.pt` |
| RL stage 2 on the toothbrush, 5 seeds | `results/bench_joint3/` | `toothbrush/joint3_s<seed>/` |
| Test without and with the gate, on the toothbrush and on the 16 known objects | `results/bench_gate/` | `toothbrush/gate/` |

The gate uses the 10 critics of the RL policy. For each critic i, `d_i = Q_i(s, RL action) - Q_i(s, no RL action)`.

| Mode | The RL action is used if |
|---|---|
| `always` | always |
| `lcb05` | mean(d) - 0.5 · std(d) > 0 |
| `mean` | mean(d) > 0 |

If the gate is closed, the robot executes SmolVLA alone.

### Gate in training

The gate can also decide during RL stage 2. To train and test these models too, set `TRAIN_GATES`:

```bash
TRAIN_GATES="qadv lcb" scripts/reproduce_bench_gate.sh
```

| Value | The RL action is used in training if | Tests of each model |
|---|---|---|
| `qadv` | mean(d) > 0 | `always`, `mean` |
| `lcb` | mean(d) - 0.5 · std(d) > 0 | `always`, `lcb05` |

The gate starts after 50,000 env steps and uses the target critics. In 20 % of the decisions that the gate rejects, the RL action is used all the same.
The models and their tests are in `toothbrush/train_<value>/`. The table at the end compares them with the models that were trained without the gate.

## Residual RL on the cup task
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
| Study 6 10 cm/far-only training and evaluation | `residual/scripts/reproduce_far_cup.sh`; first read [RL on far cups only, 10 cm wall](#rl-on-far-cups-only-10-cm-wall) |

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
| `src/t1rl/` | Env, SmolVLA client and server, SAC, replay buffer, DSRL loop |
| `configs/` | SAC settings, env settings, reward arms |
| `scripts/env_sim.sh`, `scripts/env_vla.sh` | Wrappers that activate the Isaac Lab env and the LeRobot env |
| `assets/`, `fixtures/` | Links to the folders at the root of the repo |
| `results/bench_*` | SO-101 Bench (see above) |
| `results/study3/ronly/` | Baseline residual (`run_ronly.py`), its critic gates (`dsrl_critic_gate.py`), evaluation (`eval_ronly.py`) and run check |
| `results/study3/chunk/`, `chunk_s23/` | Smooth and free residual |
| `results/study3/m5/`, `m6/`, `m1_screen/` | The layers below: action path, trainer base, evaluation runner, kinematics, Isaac start-up |
| `results/study4/` | The placements with a wider cup range, and the training env for that range (`gate1b_v3/f5b_env.py`) |
| `results/study5/` | Two-stage model (DSRL, then residual), its critic filters and its evaluation |
| `results/study6/train_a900/`, `highwall_train/` | Joint model (DSRL noise and residual in one policy) |
| `results/study6/joint_gate/`, `gate_redesign/`, `joint_traingate/`, `joint_whengate/` | Critic gates of the joint model, at test time and in training |
| `results/study6/rlood_cup_h10/` | RL on far cups only, with a 10 cm wall (see below) |

## What you must add for the cup task

| Item | Where | Used by |
|---|---|---|
| SmolVLA checkpoint, 10 demonstrations | `results/study2/jobs/s1_sft_n10/training/checkpoints/010000/pretrained_model` (sha256 in `results/study2/artifacts/selected_weak_sft.json`) | study 3 |
| SmolVLA checkpoint, 100 demonstrations (9 files) | `checkpoints/sft_locked/` (sha256 in `configs/frozen_sha256.json`) | studies 4–6 |
| SO-101 URDF `so101_new_calib.urdf` | any folder; set `SO101_URDF` to its absolute path | studies 5–6 |
| Hugging Face cache with SmolVLM2 | `RL_FINAL/cache/hf`, or set `T1RL_HF_HOME` | all runs |
| Isaac Kit cache | `cache/kit/cache` and `cache/kit/data`; empty folders are sufficient | all runs |

```bash
mkdir -p cache/kit/cache cache/kit/data
```

## Run one training run

1. Copy the Isaac Kit cache. Each run needs its own copy.

   ```bash
   mkdir -p cache/kit_chunklin_s1 && cp -a cache/kit/cache cache/kit/data cache/kit_chunklin_s1/
   ```

2. Run the smooth version, seed 1.

   ```bash
   scripts/env_sim.sh python results/study3/chunk/run_chunk.py --name CHUNKLIN-R0_s1 \
       --run_dir runs/study3/chunk/CHUNKLIN-R0_s1 --kit cache/kit_chunklin_s1
   ```

   The run writes `config.yaml`, `status.json`, `logs/` and `eval/` into the run folder.

3. Check the run.

   ```bash
   scripts/env_sim.sh python results/study3/chunk/check_run_chunk.py runs/study3/chunk/CHUNKLIN-R0_s1
   ```

   Exit code 0 means pass, 3 means that the run stopped early, and 4 means a non-finite value or a mismatch.

To run the baseline, use `results/study3/ronly/run_ronly.py --name RONLY-R0_s1` with the same `--run_dir` and `--kit` arguments.
For seeds 2 and 3 of the smooth version, use `results/study3/chunk_s23/run_chunk_s23.py`.

## Evaluate on other placements

The evaluation scripts put each object at the position that a placement file gives. To use other placements, change only `--sets`.

| File | Placements | `cup_x` | Wall height |
|---|---|---|---|
| `results/study3/m5/dev_conds.json` | 120 in 4 groups | 0.79–0.95 m | 0.05–0.13 m |
| `results/study4/conds/f5b_dev_n120.json` | 120 in 10 distance cells | 0.83–1.05 m | 0.04–0.14 m |
| `results/study6/conds/f5b_dev_h180_n120.json` | The same 120 placements | 0.83–1.05 m | 0.18 m |
| `results/study6/conds/fixwall_test_h180_n240.json` | 240 (test set) | 0.83–1.05 m | 0.18 m |

Cells 0–2 are the `inner` zone (0.83–0.89 m). Cells 3–9 are the `outer` zone (0.91–1.05 m).

Caution: Do not use the test set to train a model, to select a checkpoint, or to tune a setting.

1. Copy the Isaac Kit cache.

   ```bash
   mkdir -p cache/kit_f5b_eval && cp -a cache/kit/cache cache/kit/data cache/kit_f5b_eval/
   ```

2. Evaluate the checkpoints of a run.

   ```bash
   scripts/env_sim.sh python results/study3/ronly/eval_ronly.py --run_dir runs/study3/ronly/RONLY-R0_s1 \
       --name RONLY-R0_s1 --out runs/study4/f5b_eval/RONLY-R0_s1 --kit cache/kit_f5b_eval \
       --steps 500000,550000,600000 --sets f5b=results/study4/conds/f5b_dev_n120.json --env_seed 0
   ```

   The script writes one `eval_<step>.json` for each checkpoint into `runs/study4/f5b_eval/RONLY-R0_s1/f5b/eval/`.

3. Print the success for each distance cell.

   ```bash
   python results/study4/cells_summary.py results/study4/conds/f5b_dev_n120.json \
       runs/study4/f5b_eval/RONLY-R0_s1/f5b/eval/eval_*.json
   ```

## Hard-union training environment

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

The runner records the selected environment path, SHA-256, exact ranges, and whether frozen conditions are replayed in `config.yaml`. The default remains `original`, so prior Study3 commands and runs do not change.

## RL on far cups only, 10 cm wall

RL trains only on far cups (`cup_x` 0.91–1.05 m). The evaluation uses 120 near and 120 far placements. All walls are 10 cm high.

| Model | Training |
|---|---|
| `Aq1000h_s<k>` | Joint model, residual always on after 100,000 steps |
| `ALq1000h_s<k>` | Joint model with the DCP-LCB gate (beta 0.5) in training |
| `AFq1000h_s<k>` | Joint model with the QADV-floor gate in training |

1. Set the paths.

   ```bash
   export SO101_URDF=<absolute path of so101_new_calib.urdf>
   export T1RL_HF_HOME=<Hugging Face cache with SmolVLM2>
   ```

2. If you train your own models, delete `results/study6/rlood_cup_h10/CKPT_PINS_s6rq.json`. The file holds the sha256 values of our checkpoints.

3. Run the script. A step whose output exists is skipped.

   ```bash
   scripts/reproduce_far_cup.sh
   ```

   The script trains each model with seeds 1–5 and evaluates each model two times. It also evaluates SmolVLA alone.
   After the last evaluation, it writes the comparison to `runs/study6/rlood_cup_h10/analysis_s6rq.json`.

To train only some of the models, set `MODELS` and `SEEDS`:

```bash
MODELS=Aq SEEDS="1 2" scripts/reproduce_far_cup.sh
```
