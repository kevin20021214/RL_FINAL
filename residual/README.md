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

## Changes from the research repo

The initial copy changed two machine-specific lines. This workspace also bundles the kinematic chain required by the IK:

| File | Line | Change |
|---|---|---|
| `results/study3/m1_screen/ik3.py` | 20 | `URDF` resolves to the bundled `assets/so101_kinematics.urdf`. |
| `results/study3/m1_screen/screen_m1.py` | 44 | `MAIN` is computed from the file location (the repo root) instead of an absolute path. |
