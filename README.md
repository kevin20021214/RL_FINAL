# Reaching Beyond Demonstrations: When Should a Residual Policy Correct a Frozen VLA?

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
| `env_isaaclab` | Python 3.11, Isaac Sim 5.0.0, Isaac Lab 2.2.0 and PyTorch 2.7.0+cu128 for Cup. Bench uses Isaac Sim 5.1.0 and Isaac Lab 2.3. Both require NumPy, SciPy, PyYAML, Matplotlib, pytest |
| `lerobot_so101` | Python 3.12, LeRobot 0.6.0 with SmolVLA support. Bench training also requires the training extras, Hugging Face Datasets and PyAV. |

The cup simulator loads the robot USD from Isaac Nucleus. For Bench, follow the pinned checkout, patch and download instructions at the top of [the Bench driver](residual/scripts/reproduce_bench_gate.sh).
The two Python packages share the name `t1rl`. The experiment launchers select `residual/src` automatically. Use `PYTHONPATH=src` only for the root package and its tests.

Run these CPU checks at the repository root before downloading weights.

```bash
conda activate env_isaaclab
python scripts/check_reproducibility.py --skip-assets
PYTHONPATH=src python -m pytest -q tests
```

## Download the weights

The SmolVLA checkpoints and the far-cup URDF are public on [Hugging Face](https://huggingface.co/Maxwell-HSU/so101-residual-rl-smolvla). Run the commands at the repository root in `lerobot_so101`. The files go to the paths that the code expects.

1. Download the SmolVLM2 backbone. All experiments need it.

   ```bash
   V=large_files/hf_cache/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct R=7b375e1b73b11138ff12fe22c8f2822d8fe03467
   HF_HOME=large_files/hf_cache hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct --revision $R --exclude "onnx/*"
   mkdir -p $V/refs && printf $R > $V/refs/main
   ```

2. Download the files of the experiment that you want to run. Each checkpoint is about 0.9 GB.

   ```bash
   # Cup over a wall
   hf download Maxwell-HSU/so101-residual-rl-smolvla --local-dir . --include "large_files/*"
   # Far cups: checkpoint and URDF
   hf download Maxwell-HSU/so101-residual-rl-smolvla --local-dir . --include "residual/checkpoints/*" --include "residual/so101_new_calib.urdf"
   # SO-101 Bench, optional: the driver then skips the SmolVLA training (about 4 hours)
   hf download Maxwell-HSU/so101-residual-rl-smolvla --local-dir . --include "residual/runs/*"
   ```

## SO-101 Bench

After preparing the downloads, check the expected directories and start the pipeline. The driver uses GPU 0 for BC and clears the CUDA visibility mask. Use a host where the default GPU is available.

```bash
python scripts/check_reproducibility.py --workflow bench --require-assets
residual/scripts/reproduce_bench_gate.sh
```

Set `TRAIN_GATES="mean lcb"` when invoking the driver to include training-time gates. The final table compares success rates with and without intervention. See [experiment details](residual/README.md) for outputs and partial runs.

## Cup over a wall

First [download the weights](#download-the-weights). The selected demonstration subsets for the cup checkpoints are not public. The Bench fine-tuning pipeline uses a different dataset.

| Input | Path relative to this repository |
|---|---|
| Weak SmolVLA, 10 demos | `large_files/checkpoints/smolvla_weak_n10_study2/` |
| Offline SmolVLM2 cache including hub snapshots and symlink targets | `large_files/hf_cache/` |
| Far-cup experiment only | `residual/checkpoints/sft_locked/` and `residual/so101_new_calib.urdf` |

Keep the model, config and processors together. The [manifest](reproducibility/manifest.json) pins the condition sets and identifies the checkpoint hash lists. Only the weak model's two JSON configs have alternate accepted hashes.

```bash
python scripts/check_reproducibility.py --workflow when-gate-smoke --require-assets
python -m experiments.run_when_gate --gate mean --seeds 1 --smoke-steps 2048 --gpu 0 --legacy-isaac-workarounds --gate-handoff-steps 1024 --execute
```

The Python launchers print a plan unless you pass `--execute`. The smoke command above runs eight chunks and switches to the critic gate at 1,024 steps. It skips development evaluation. Check the run's `status.json` for `stopped: complete`, 2,048 environment steps and nonzero actor and critic updates.

The Cup commands use `--legacy-isaac-workarounds` for Isaac Sim 5.0. It selects the visible GPU for rendering and avoids a renderer stall during scene setup. Run one simulator job at a time per checkout because training and evaluation share a lock.

### Training

Each command runs seeds 1–5 sequentially on one GPU. Each seed trains to 600k and resumes to 1M requested environment steps. Running the command again creates new timestamped runs.

```bash
python -m experiments.run_when_gate --gate progressive --gpu 0 --legacy-isaac-workarounds --execute
python -m experiments.run_when_gate --gate mean --gpu 0 --legacy-isaac-workarounds --execute
python -m experiments.run_when_gate --gate lcb --gpu 0 --legacy-isaac-workarounds --execute
```

For Hard-union add `--training-distribution hard-f5b-union` to each command. See [gate definitions and reset ranges](residual/README.md#cup-task).
Outputs go to `residual/runs/reproduction/<distribution>/<gate>/<run>/`. Check `status.json` for completion and `logs/eval.jsonl` for the development curve.

After all 15 original runs finish, generate a curve, per-seed CSV and mean ± sample SD table. Use a directory with one complete run per gate and seed.

```bash
python -m experiments.summarize_training \
  --run-root residual/runs/reproduction/original --out runs/summary
```

For Hard-union, change the run root to `residual/runs/reproduction/hard-f5b-union` and add `--training-distribution hard-f5b-union`. To include the β=1 ablation, pass `--gates progressive mean lcb lcb_b100`. Use a separate output directory for each comparison. The training JSON includes seed-paired differences from Progressive. Hard-union reports also break down final success by zone and 2 cm wall-height bins.

### Evaluation

Set `RUN` to a completed Mean seed-1 directory relative to `residual/`. Replace the placeholder with the full directory name of the formal run, excluding the smoke run. Use a fresh output and Kit directory per job. The final 1M checkpoint is at 1,000,192 steps because each batch advances 256 steps. For a 600k run use `--step 600064`.

```bash
RUN=runs/reproduction/original/mean/REPLACE_WITH_RUN_DIRECTORY
python -m experiments.evaluate_when_gate --run-dir "$RUN" --policy-name mean \
  --seed 1 --gate-set native_1m --gpu 0 --out runs/eval/mean_s1 --kit cache/eval_mean_s1 --legacy-isaac-workarounds --execute
```

Use `primary_1m` for the three-way cross-gate comparison or `base_only` for SmolVLA alone. Set `--conditions` explicitly for [other placements](residual/README.md#evaluation-sets). Each output's `status.json` records the gate summaries.

Place each evaluation in a separate child directory of `residual/runs/eval/`. Use one condition set, checkpoint step and gate protocol per comparison. A single `base_only` run can be included alongside trained policies.

```bash
python -m experiments.summarize_evaluation --eval-root residual/runs/eval --out runs/summary --seeds 1
```

The report includes all policies found under the root and expects seeds 1–5 for each trained policy. The example selects just seed 1. Remove `--seeds 1` for the full comparison. For older 600k runs add `--step 600064`. If the recorded conditions file has moved, pass `--conditions` relative to the repository root. Its SHA-256 must match the runs.

See `EVALUATION_SUMMARY.md` for success rates, intervention rates and paired differences from always applying the residual. CSV files contain individual runs and episodes. JSON includes per-cell and zone statistics when available.

### Other cup baselines

For the original DSRL noise policy, activate the simulator environment and run the following from the repository root. Use `--agent zero_noise --eval-only` in place of `--agent sac_noise` for frozen SmolVLA alone, with a fresh output path.

```bash
export HF_HOME="$PWD/large_files/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PYTHONPATH=src python -m t1rl.loop.train --config configs/study2.yaml --agent sac_noise --arm R0 --seed 0 --out runs/r0_s0
```

See [the agent interface](src/t1rl/rl/agents/base.py), [SAC settings](configs/sac.yaml) and [the Cartesian offset diagnostic](src/t1rl/loop/p0.py).
