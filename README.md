# Critic-gated residual RL for SO-101

When should a robot apply an RL correction to a frozen SmolVLA policy? We study this question on two tasks in Isaac Lab.

| Experiment | Training | Evaluation |
|---|---|---|
| [SO-101 Bench](residual/README.md#critic-gate-on-so-101-bench) | Fine-tune SmolVLA on 3,629 demonstrations, then train RL on a purple toothbrush | Compare the new object with 16 objects seen in demonstrations |
| [Cup over a wall](residual/README.md#cup-task) | Train joint corrections on a frozen 10-demo SmolVLA | Compare training gates and evaluation gates across placements and wall heights |
| [Far cups](residual/README.md#rl-on-far-cups-only-10-cm-wall) | Train noise and residual actions jointly on far cups with a 100-demo SmolVLA | Measure transfer to near cups at a fixed 10 cm wall height |

## Setup

Use a Git clone on Linux with an NVIDIA GPU. Keep the `residual/assets` and `residual/fixtures` symlinks intact.
The simulator and policy server run in separate Conda environments. Make the Conda executable available on PATH or set `T1RL_CONDA_EXE` to its absolute path.

| Environment | Dependencies |
|---|---|
| `env_isaaclab` | Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3 for Bench or v2.2.1 for the original cup runs, PyTorch, NumPy, SciPy, PyYAML, Matplotlib, pytest |
| `lerobot_so101` | Python 3.12, LeRobot 0.6.0 with SmolVLA support. Bench training also requires the training extras, Hugging Face Datasets and PyAV. |

The cup simulator loads the robot USD from Isaac Nucleus. For Bench, follow the pinned checkout, patch and download instructions at the top of [the Bench driver](residual/scripts/reproduce_bench_gate.sh).
The two Python packages share the name `t1rl`. The experiment launchers select `residual/src` automatically. Use `PYTHONPATH=src` only for the root package and its tests.

Run these CPU checks at the repository root before downloading weights.

```bash
conda activate env_isaaclab
python scripts/check_reproducibility.py --skip-assets
PYTHONPATH=src python -m pytest -q tests
```

## SO-101 Bench

After preparing the downloads, check the expected directories and start the pipeline. The driver uses GPU 0 for BC and clears the CUDA visibility mask. Use a host where the default GPU is available.

```bash
python scripts/check_reproducibility.py --workflow bench --require-assets
residual/scripts/reproduce_bench_gate.sh
```

Set `TRAIN_GATES="qadv lcb"` when invoking the driver to include training-time gates. The final table compares success rates with and without intervention. See [experiment details](residual/README.md) for outputs and partial runs.

## Cup over a wall

Obtain the task-specific checkpoints from the project authors. This repository has no public download URL for these weights. The original selected demonstration subsets are also external. The Bench fine-tuning pipeline uses a different dataset.

| Input | Path relative to this repository |
|---|---|
| Weak SmolVLA, 10 demos | `large_files/checkpoints/smolvla_weak_n10_study2/` |
| Offline SmolVLM2 cache including hub snapshots and symlink targets | `large_files/hf_cache/` |
| Far-cup experiment only | `residual/checkpoints/sft_locked/` and `residual/so101_new_calib.urdf` |

Keep the model, config and processors together. The [manifest](reproducibility/manifest.json) pins the condition sets and identifies the checkpoint hash lists. Only the weak model's two JSON configs have alternate accepted hashes.

```bash
python scripts/check_reproducibility.py --workflow when-gate-smoke --require-assets
python -m experiments.run_when_gate --gate qadv_floor --seeds 1 --smoke-steps 2048 --gpu 0
```

The Python launchers print a plan by default. Append `--execute` to run it. A short smoke checks startup and learning. To exercise the gate handoff during smoke, add `--gate-handoff-steps 1024`.

### Training

Each command runs seeds 1–5 sequentially on one GPU. Each seed trains to 600k and resumes to 1M requested environment steps. Running the command again creates new timestamped runs.

```bash
python -m experiments.run_when_gate --gate progressive --gpu 0 --execute
python -m experiments.run_when_gate --gate qadv_floor --gpu 0 --execute
python -m experiments.run_when_gate --gate dcp_lcb --gpu 0 --execute
```

For Hard-union add `--training-distribution hard-f5b-union` to each command. See [gate definitions and reset ranges](residual/README.md#cup-task).
Outputs go to `residual/runs/reproduction/<distribution>/<gate>/<run>/`. Check `status.json` for completion and `logs/eval.jsonl` for the development curve.

After all 15 original runs finish, generate a curve, per-seed CSV and mean ± sample SD table. Use a directory with one complete run per gate and seed.

```bash
python scripts/summarize_primary_gate_comparison.py --mode training \
  --run-root residual/runs/reproduction/original --out runs/summary
```

### Evaluation

Set `RUN` to a completed seed-1 directory relative to `residual/`. Use a fresh output and Kit directory per job. The final 1M checkpoint is at 1,000,192 steps because each batch advances 256 steps. For a 600k run use `--step 600064`.

```bash
RUN=runs/reproduction/original/qadv_floor/REPLACE_WITH_RUN_DIRECTORY
python -m experiments.evaluate_when_gate --run-dir "$RUN" --policy-name qadv_floor \
  --seed 1 --gate-set native_1m --gpu 0 --out runs/eval/qadv_s1 --kit cache/eval_qadv_s1 --execute
```

Use `primary_1m` for the three-way cross-gate comparison or `base_only` for SmolVLA alone. Set `--conditions` explicitly for [other placements](residual/README.md#evaluation-sets). Each output's `status.json` records the gate summaries.

### Other cup baselines

For the original DSRL noise policy, activate the simulator environment and run the following from the repository root. Use `--agent zero_noise --eval-only` in place of `--agent sac_noise` for frozen SmolVLA alone, with a fresh output path.

```bash
export HF_HOME="$PWD/large_files/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PYTHONPATH=src python -m t1rl.loop.train --config configs/study2.yaml --agent sac_noise --arm R0 --seed 0 --out runs/r0_s0
```

See [the agent interface](src/t1rl/rl/agents/base.py), [SAC settings](configs/sac.yaml) and [the Cartesian offset diagnostic](src/t1rl/loop/p0.py).
